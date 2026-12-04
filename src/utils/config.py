"""YAML configuration loading with `_base_` inheritance."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load a YAML config. `_base_: other.yaml` is resolved relative to the config's folder."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        base_path = path.parent / base
        if not base_path.exists():
            base_path = Path(base)
        cfg = deep_update(load_config(base_path), cfg)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def get_device(pref: str = "auto"):
    import torch

    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable - falling back to CPU")
        return torch.device("cpu")
    return torch.device(pref)
