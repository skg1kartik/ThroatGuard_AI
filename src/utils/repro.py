"""Experiment metadata: environment, config, dataset version, seed."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> Optional[str]:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def collect_metadata(cfg: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    import torch

    data = cfg.get("data", {})
    manifest = data.get("manifest")
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": _git_commit(),
        "seed": cfg.get("seed"),
        "dataset": data.get("dataset"),
        "dataset_version": data.get("dataset_version"),
        "manifest_sha256": file_sha256(manifest) if manifest else None,
        "model_config": cfg.get("model"),
        "training_config": cfg.get("training"),
        "config": cfg,
    }
    if extra:
        meta.update(extra)
    return meta


def save_metadata(meta: Dict[str, Any], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    return out_path
