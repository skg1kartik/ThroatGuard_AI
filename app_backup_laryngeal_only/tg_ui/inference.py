"""App-side inference service: lazy model loading, request serialisation, temp-file hygiene and error mapping.

The ML code in src/ is untouched by presentation concerns. This module only (1) calls the existing pipeline,
(2) keeps the uploaded image on disk for the shortest possible time, and (3) turns exceptions into structured,
user-presentable outcomes. It never substitutes demo output for a real result.
"""
from __future__ import annotations

import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from src.utils import readiness

ROOT = readiness.ROOT
CONFIG_PATH = ROOT / "configs" / "ensemble.yaml"


@dataclass
class Outcome:
    """Result of one analysis attempt. kind: ok | unavailable | dependencies | error."""
    kind: str
    filename: str = ""
    domain: str = ""
    message: str = ""
    result: Dict[str, Any] = field(default_factory=dict)
    arrays: Optional[Dict[str, Any]] = None        # numpy rgb + heatmap for the explanation views
    readiness: Dict[str, Any] = field(default_factory=dict)
    analysed_at: str = ""
    seconds: float = 0.0
    settings: Dict[str, Any] = field(default_factory=dict)


@st.cache_resource(show_spinner=False)
def _lock() -> threading.Lock:
    return threading.Lock()


@st.cache_resource(show_spinner=False)
def _pipeline(config_path: str):
    """One shared pipeline instance (models are loaded lazily per domain by the pipeline itself)."""
    from src.inference.pipeline import ThroatGuardPipeline   # imported here so the UI starts even without torch
    return ThroatGuardPipeline.from_config(config_path)


def analyse(filename: str, data: bytes, domain: str, *, threshold: float, explain: bool, method: Optional[str]) -> Outcome:
    """Run the real inference pipeline on an uploaded image and return a structured Outcome."""
    rd = readiness.domain_readiness(domain, ROOT)
    base = Outcome(kind="error", filename=filename, domain=domain, readiness=rd,
                   analysed_at=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                   settings={"threshold": threshold, "explain": explain, "method": method})
    if rd["missing_dependencies"]:
        base.kind, base.message = "dependencies", "Required Python packages are not installed: " + ", ".join(rd["missing_dependencies"])
        return base
    if not rd["ready"]:
        base.kind, base.message = "unavailable", "Model checkpoints are not installed for this pipeline."
        return base
    t0 = time.time()
    try:
        from src.inference.pipeline import CheckpointNotFoundError
        suffix = Path(filename).suffix.lower() or ".png"
        # The image exists on disk only inside this block and is deleted afterwards. Explanation figures are written
        # to the same temporary directory, so no patient-derived file persists after the request.
        with tempfile.TemporaryDirectory(prefix="tg_") as tmp:
            img_path = Path(tmp) / f"upload{suffix}"
            img_path.write_bytes(data)
            with _lock():
                pipe = _pipeline(str(CONFIG_PATH))
                res = pipe.predict(str(img_path), domain, explain_result=explain, output_dir=str(Path(tmp) / "explain"),
                                   uncertainty_threshold=threshold, ensemble_method=method, return_arrays=True)
        arrays = res.pop("_explanation", None)
        res.pop("image", None)                         # temp path is meaningless after cleanup
        res["explanation_path"] = None                 # the figure lived in the temp dir; the UI redraws from arrays
        base.kind, base.result, base.arrays, base.seconds = "ok", res, arrays, time.time() - t0
        return base
    except CheckpointNotFoundError as exc:
        base.kind, base.message = "unavailable", str(exc)
    except ImportError as exc:
        base.kind, base.message = "dependencies", f"A required package could not be imported: {exc}"
    except FileNotFoundError as exc:
        base.kind, base.message = "unavailable", f"A required file was not found: {exc}"
    except ValueError as exc:
        base.message = f"The image or configuration was rejected: {exc}"
    except Exception as exc:  # noqa: BLE001 - surfaced to the user, never hidden or replaced by demo output
        base.message = f"{type(exc).__name__}: {exc}"
    base.seconds = time.time() - t0
    return base
