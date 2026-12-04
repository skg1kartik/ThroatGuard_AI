"""Synthetic data helpers for tests / smoke tests ONLY (random images carry no clinical meaning)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

TINY = {"efficientnet": "efficientnet_b0", "convnext": "convnext_atto", "vit": "vit_tiny_patch16_224"}


def make_synthetic_folder_dataset(root: Path, classes=("healthy", "cancer"), n_patients_per_class=8, imgs_per_patient=3,
                                  size=96, seed=0) -> Path:
    """root/<class>/P<id>_<k>.png - class-dependent mean colour so training has a learnable signal."""
    rng = np.random.RandomState(seed)
    for ci, c in enumerate(classes):
        d = Path(root) / c
        d.mkdir(parents=True, exist_ok=True)
        for p in range(n_patients_per_class):
            pid = f"P{ci}{p:03d}"
            for k in range(imgs_per_patient):
                base = np.array([60 + 100 * ci, 110, 160 - 80 * ci])
                arr = np.clip(base + rng.normal(0, 25, (size, size, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(d / f"{pid}_{k}.png")
    return Path(root)


def make_synthetic_cfg(img_root: Path, work_dir: str, classes=("healthy", "cancer"), image_size: int = 64) -> Dict[str, Any]:
    from .config import load_config
    repo = Path(__file__).resolve().parents[2]
    cfg = load_config(repo / "configs" / "base.yaml")
    cfg["data"].update({"dataset": "synthetic", "domain": "oral", "root": str(img_root), "adapter": "folder",
                        "manifest": str(Path(work_dir) / "manifest.csv"), "splits_dir": str(Path(work_dir) / "splits"),
                        "label_map": {c: c for c in classes}, "class_order": list(classes), "patient_id_regex": r"^(P\d+)_",
                        "image_size": image_size})
    cfg["model"].update({"pretrained": False, "image_size": image_size, "timm_names": TINY})
    cfg["training"].update({"epochs": 2, "batch_size": 8, "amp": False, "early_stopping_patience": 5, "warmup_epochs": 0})
    cfg["ensemble"].update({"stacking": True, "gating_cfg": {**cfg["ensemble"]["gating_cfg"], "epochs": 50, "patience": 10}})
    cfg["paths"] = {"checkpoints": str(Path(work_dir) / "checkpoints"), "results": str(Path(work_dir) / "results")}
    cfg["inference"]["results_dir"] = str(Path(work_dir) / "results")
    cfg["pipelines"] = {"oral": {"dataset": "synthetic", "models": ["convnext", "vit", "efficientnet"]}}
    return cfg
