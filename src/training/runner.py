"""High-level training entry points used by scripts/train_model.py and scripts/train_all.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..data.loaders import build_data_bundle
from ..models.model_factory import build_model_from_config, canonical_name
from ..utils.config import get_device
from ..utils.repro import collect_metadata, save_metadata
from ..utils.seed import set_seed
from .losses import MultiTaskLoss, build_loss
from .trainer import Trainer


def checkpoint_dir(cfg: Dict[str, Any], model_name: str) -> Path:
    return Path(cfg.get("paths", {}).get("checkpoints", "checkpoints")) / cfg["data"]["dataset"] / canonical_name(model_name)


def run_training(cfg: Dict[str, Any], model_name: str, verbose: bool = True) -> Path:
    if cfg["data"].get("dataset") == "ocelot":
        raise NotImplementedError("OCELOT is not a classification dataset - training on it is not supported.")
    set_seed(cfg.get("seed", 42), cfg.get("deterministic", False))
    device = get_device(cfg.get("device", "auto"))
    tr = cfg.get("training", {})
    multitask = bool(tr.get("multitask", False))
    bundle = build_data_bundle(cfg, multitask=multitask)
    primary = bundle.primary_task
    model = build_model_from_config(
        cfg, model_name, num_classes=len(bundle.class_names),
        task_classes=bundle.task_classes if multitask else None, primary_task=primary)
    if multitask:
        tw = tr.get("task_loss_weights", {})
        cmaps = {t: {c: i for i, c in enumerate(cl)} for t, cl in bundle.task_classes.items()}
        losses = {}
        for t, cl in bundle.task_classes.items():
            if t == primary:
                w = bundle.class_weights
            else:
                import numpy as np
                from ..training.losses import compute_class_weights
                y = np.array([cmaps[t][str(v)] for v in bundle.dfs["train"][t].dropna()])
                w = compute_class_weights(y, len(cl), split="train") if len(y) else None
            losses[t] = build_loss(tr.get("loss", "weighted_ce"), w, tr.get("focal_gamma", 2.0), tr.get("label_smoothing", 0.0), device)
        loss_fn = MultiTaskLoss(losses, tw)
    else:
        loss_fn = build_loss(tr.get("loss", "weighted_ce"), bundle.class_weights, tr.get("focal_gamma", 2.0),
                             tr.get("label_smoothing", 0.0), device)
    out_dir = checkpoint_dir(cfg, model_name)
    meta = collect_metadata(cfg, {"model_name": canonical_name(model_name), "classes": bundle.task_classes,
                                  "split_info": bundle.split_info, "device": str(device)})
    save_metadata(meta, out_dir / "run_metadata.json")
    trainer = Trainer(model, loss_fn, device, tr, out_dir, canonical_name(model_name), bundle.task_classes, primary,
                      bundle.preprocessing, multitask=multitask,
                      extra_meta={"seed": cfg.get("seed"), "dataset": cfg["data"]["dataset"], "domain": cfg["data"].get("domain")},
                      verbose=verbose)
    trainer.fit(bundle.loaders["train"], bundle.loaders["val"])
    return out_dir / "best.pt"
