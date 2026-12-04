"""Fit calibration + weighting + gating (+ stacking) for one domain pipeline on VALIDATION data only."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from ..data.loaders import build_data_bundle
from ..evaluation.predict import collect_outputs
from ..models.model_factory import load_checkpoint_model
from ..utils.config import get_device
from ..utils.repro import save_metadata
from ..utils.seed import set_seed
from .calibration import fit_temperature, plot_reliability_diagram, softmax_np
from .ensemble import fit_stacking, score_models, static_weights_from_scores
from .gating import build_gating_features, fit_gating


def artifact_path(cfg: Dict[str, Any]) -> Path:
    return Path(cfg.get("paths", {}).get("checkpoints", "checkpoints")) / cfg["data"]["dataset"] / "ensemble.pt"


def load_member_models(cfg: Dict[str, Any], model_names, device):
    ckdir = Path(cfg.get("paths", {}).get("checkpoints", "checkpoints")) / cfg["data"]["dataset"]
    models = {}
    for n in model_names:
        p = ckdir / n / "best.pt"
        if not p.exists():
            print(f"[warn] checkpoint missing for {n}: {p} - skipped")
            continue
        models[n], _ = load_checkpoint_model(p, device)
    if not models:
        raise FileNotFoundError(f"No trained checkpoints found under {ckdir}. Train first (scripts/train_model.py).")
    return models


def fit_pipeline_ensemble(cfg: Dict[str, Any], model_names, verbose: bool = True) -> Path:
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    ens = cfg.get("ensemble", {})
    bundle = build_data_bundle(cfg, multitask=False, for_training=False)
    models = load_member_models(cfg, model_names, device)
    names = list(models)
    # For the laryngeal research experiment, silently fitting a partial ensemble would
    # make the advertised five-model comparison misleading. Fail with an actionable list.
    if cfg.get("ensemble", {}).get("require_all_models", False):
        missing = [n for n in model_names if n not in models]
        if missing:
            raise FileNotFoundError(
                "Cannot fit the complete adaptive ensemble. Missing trained checkpoints for: "
                + ", ".join(missing)
                + ". Train each model first; expected checkpoints are under checkpoints/"
                + cfg["data"]["dataset"] + "/<model>/best.pt"
            )
    gcfg = ens.get("gating_cfg", {})
    emb_model = gcfg.get("embedding_model") or names[0]
    outs = {n: collect_outputs(m, bundle.loaders["val"], device, bundle.primary_task, want_features=(n == emb_model)) for n, m in models.items()}
    labels = outs[names[0]]["labels"]
    temps, cal = {}, []
    for n in names:
        temps[n] = fit_temperature(outs[n]["logits"], labels, split="val")
        cal.append(softmax_np(outs[n]["logits"], temps[n]))
    cal = np.stack(cal, axis=1)                                   # (N, M, C)
    scores = score_models(cal, labels, names, bundle.class_names)
    weights = static_weights_from_scores(scores, names, float(ens.get("weight_temperature", 0.5)))
    art: Dict[str, Any] = {"model_names": names, "class_names": bundle.class_names, "task": bundle.primary_task,
                           "temperatures": temps, "static_weights": weights, "val_scores": scores,
                           "dataset": cfg["data"]["dataset"], "domain": cfg["data"].get("domain"),
                           "feature_mode": gcfg.get("feature_mode", "probs"), "embedding_model": emb_model,
                           "fitted_on": "val", "seed": cfg.get("seed")}
    if ens.get("gating", True) and len(names) > 1:
        mode = art["feature_mode"]
        feats = build_gating_features(cal, outs[emb_model]["features"], mode)
        groups = bundle.dfs["val"]["patient_id"].tolist() if len(bundle.dfs["val"]) == len(labels) else None
        net, hist = fit_gating(feats, cal, labels, groups, hidden=gcfg.get("hidden", 64), dropout=gcfg.get("dropout", 0.1),
                               epochs=gcfg.get("epochs", 300), lr=gcfg.get("lr", 5e-3), weight_decay=gcfg.get("weight_decay", 1e-2),
                               uniform_reg=gcfg.get("uniform_reg", 0.05), patience=gcfg.get("patience", 30),
                               holdout_fraction=gcfg.get("holdout_fraction", 0.2), seed=cfg.get("seed", 42), split="val")
        art["gating"] = {"state": net.state_dict(), "in_dim": net.in_dim, "n_models": net.n_models, "hidden": net.hidden}
    if ens.get("stacking", False) and len(names) > 1:
        art["stacking"] = fit_stacking(cal, labels, len(bundle.class_names), split="val")
    out = artifact_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(art, out)
    save_metadata({"ensemble_artifact": str(out), "val_scores": scores, "temperatures": temps, "static_weights": weights},
                  out.with_suffix(".json"))
    # reliability diagrams (validation) before/after calibration
    for i, n in enumerate(names):
        plot_reliability_diagram(softmax_np(outs[n]["logits"]), labels, f"results/calibration/{cfg['data']['dataset']}_{n}_val_before.png", f"{n} val (uncalibrated)")
        plot_reliability_diagram(cal[:, i], labels, f"results/calibration/{cfg['data']['dataset']}_{n}_val_after.png", f"{n} val (T={temps[n]:.2f})")
    if verbose:
        print(f"[ensemble] saved {out}\n  temperatures={temps}\n  static_weights={weights}")
    return out
