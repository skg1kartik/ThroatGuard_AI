"""Optional adapter for externally provided OSCC weights / embeddings (e.g. Zenodo 19551358), if available LOCALLY.

Nothing is downloaded. Weights are loaded only when enough parameter names/shapes match the target backbone;
otherwise a clear error is raised (no silent partial/incorrect loading).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch


def _read_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    obj = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_state", "state_dict", "model"):
        if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
            obj = obj[key]
            break
    if not isinstance(obj, dict):
        raise ValueError("Unrecognised weight file format (expected a state_dict).")
    return {k.replace("module.", "", 1): v for k, v in obj.items() if torch.is_tensor(v)}


def load_external_weights(model: torch.nn.Module, path: str | Path, min_match: float = 0.8) -> Dict[str, float]:
    """Load matching tensors into `model.backbone`; classifier heads are skipped (dataset-specific)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - obtain the weights yourself and place them locally.")
    sd = _read_state_dict(path)
    target = model.backbone.state_dict()
    sd = {(k[len("backbone."):] if k.startswith("backbone.") else k): v for k, v in sd.items()}
    ok = {k: v for k, v in sd.items() if k in target and target[k].shape == v.shape}
    frac = len(ok) / max(len(target), 1)
    if frac < min_match:
        raise ValueError(f"Only {frac:.0%} of backbone tensors match (< {min_match:.0%}); incompatible architecture. Not loading.")
    model.backbone.load_state_dict(ok, strict=False)
    return {"matched": len(ok), "total": len(target), "fraction": frac}


def load_external_embeddings(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".npz":
        z = np.load(path)
        return z[list(z.keys())[0]]
    if path.suffix == ".csv":
        return np.loadtxt(path, delimiter=",")
    raise ValueError("Supported embedding formats: .npy .npz .csv")
