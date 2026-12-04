"""Three-fold patient-group CV for the laryngeal dataset.

This is intentionally separate from the original train/evaluate pipeline.
It uses the published FOLD 1/2/3 groups, fixed-epoch training, and no
validation-driven selection, calibration, gating, or learned ensemble weights.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import _bootstrap  # noqa: F401
from src.data.loaders import build_data_bundle
from src.evaluation.metrics import compute_metrics, per_class_table
from src.evaluation.predict import collect_outputs
from src.models.model_factory import build_model_from_config, canonical_name, save_checkpoint
from src.training.losses import MultiTaskLoss, build_loss
from src.training.trainer import Trainer
from src.utils.config import get_device, load_config
from src.utils.repro import collect_metadata, save_metadata
from src.utils.seed import set_seed


PROJECT_ROOT = Path.cwd()
SOURCE_SPLITS = PROJECT_ROOT / "data" / "splits" / "laryngeal"
FOLD_NAMES = ("FOLD 1", "FOLD 2", "FOLD 3")
DEFAULT_MODELS = ("efficientnet", "convnext", "swin", "vit", "beit")
METRIC_KEYS = (
    "accuracy", "balanced_accuracy", "precision", "recall", "f1",
    "sensitivity", "specificity", "roc_auc", "pr_auc", "mcc", "ece", "brier",
)


def read_source_folds() -> dict[str, pd.DataFrame]:
    """Read the existing three fold CSVs without modifying them."""
    files = {
        "FOLD 1": SOURCE_SPLITS / "train.csv",
        "FOLD 2": SOURCE_SPLITS / "val.csv",
        "FOLD 3": SOURCE_SPLITS / "test.csv",
    }
    folds = {name: pd.read_csv(path) for name, path in files.items()}
    expected_cols = list(folds["FOLD 1"].columns)
    for name, frame in folds.items():
        if list(frame.columns) != expected_cols:
            raise ValueError(f"{name} has different CSV columns.")
        if len(frame) != 440:
            raise ValueError(f"{name} expected 440 rows, found {len(frame)}.")
        if frame["path"].isna().any() or frame["label"].isna().any():
            raise ValueError(f"{name} contains missing paths or labels.")
        if not frame["path"].astype(str).str.contains(name.replace(" ", r"\s+"), regex=True).all():
            raise ValueError(f"{name} CSV contains paths outside {name}.")
    return folds


def create_fold_splits(folds: dict[str, pd.DataFrame], held_out: str, out_dir: Path) -> dict:
    """Write train=other two source folds, val=empty, test=held-out fold."""
    train_parts = [df for name, df in folds.items() if name != held_out]
    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = folds[held_out].copy().reset_index(drop=True)
    val_df = pd.DataFrame(columns=list(train_df.columns))

    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    info = {
        "experiment": "laryngeal_three_fold_patient_group_cv",
        "held_out_fold": held_out,
        "training_folds": [name for name in folds if name != held_out],
        "train_rows": int(len(train_df)),
        "validation_rows": 0,
        "test_rows": int(len(test_df)),
        "patient_grouping_basis": (
            "Original FOLD 1/2/3 are documented as patient-level folds in the "
            "source paper; individual patient IDs are not available in the patch CSVs."
        ),
        "validation_policy": "No validation split; fixed epoch schedule; no early stopping.",
        "test_policy": "Held-out fold used only for final evaluation in this run.",
        "prior_exposure_note": (
            "Follow-up CV analysis after prior inspection of the original FOLD 3 test results; "
            "not a fully untouched or preregistered evaluation."
        ),
    }
    (out_dir / "split_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def build_bundle_preserving_original_metadata(cfg):
    """Build loaders without leaving changes to the original class metadata file."""
    metadata_path = PROJECT_ROOT / "data" / "metadata" / "laryngeal_classes.json"
    original_bytes = metadata_path.read_bytes() if metadata_path.exists() else None
    try:
        return build_data_bundle(cfg, multitask=False, for_training=True)
    finally:
        if original_bytes is None:
            if metadata_path.exists():
                metadata_path.unlink()
        else:
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path.write_bytes(original_bytes)


def build_loss_fn(cfg, bundle, device):
    tr = cfg.get("training", {})
    return build_loss(
        tr.get("loss", "weighted_ce"),
        bundle.class_weights,
        tr.get("focal_gamma", 2.0),
        tr.get("label_smoothing", 0.0),
        device,
    )


def train_one_model(cfg, model_name: str, bundle, device, out_dir: Path, seed: int, verbose=True):
    """Train for exactly cfg.training.epochs epochs; never inspect validation/test."""
    set_seed(seed, cfg.get("deterministic", False))
    model_name = canonical_name(model_name)
    tr_cfg = dict(cfg.get("training", {}))
    tr_cfg["monitor"] = "fixed_epochs"
    model = build_model_from_config(
        cfg, model_name, num_classes=len(bundle.class_names),
        task_classes=None, primary_task=bundle.primary_task,
    )
    loss_fn = build_loss_fn(cfg, bundle, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = collect_metadata(
        cfg,
        {
            "model_name": model_name,
            "classes": bundle.task_classes,
            "split_info": bundle.split_info,
            "device": str(device),
            "training_policy": "fixed_epochs_no_validation_no_early_stopping",
            "seed": seed,
        },
    )
    save_metadata(meta, out_dir / "run_metadata.json")

    trainer = Trainer(
        model, loss_fn, device, tr_cfg, out_dir, model_name,
        bundle.task_classes, bundle.primary_task, bundle.preprocessing,
        multitask=False,
        extra_meta={
            "seed": seed,
            "dataset": cfg["data"]["dataset"],
            "domain": cfg["data"].get("domain"),
            "cv_protocol": "three_fold_patient_group_cv",
            "validation_used": False,
        },
        verbose=verbose,
    )

    history = []
    epochs = int(tr_cfg.get("epochs", 30))
    for epoch in range(1, epochs + 1):
        train_loss = trainer.train_epoch(bundle.loaders["train"])
        lr = trainer.opt.param_groups[0]["lr"]
        if trainer.sched is not None:
            trainer.sched.step()
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": lr,
        })
        if verbose:
            print(
                f"[{model_name}] epoch {epoch:03d}/{epochs:03d} "
                f"train_loss={train_loss:.5f} lr={lr:.7g}"
            )

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    save_checkpoint(
        out_dir / "final.pt",
        trainer.model,
        model_name,
        bundle.class_names,
        bundle.preprocessing,
        extra={
            "epoch": epochs,
            "seed": seed,
            "dataset": cfg["data"]["dataset"],
            "cv_protocol": "three_fold_patient_group_cv",
            "validation_used": False,
            "training_folds": cfg["data"]["cv_training_folds"],
            "held_out_fold": cfg["data"]["cv_held_out_fold"],
        },
    )
    return out_dir / "final.pt"


def probabilities_from_logits(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax with no temperature calibration."""
    x = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def evaluate_fold(cfg, model_names, bundle, device, checkpoint_root: Path, result_dir: Path):
    result_dir.mkdir(parents=True, exist_ok=True)
    test_loader = bundle.loaders["test"]
    all_probs = {}
    y_reference = None
    timing = {}

    for name in model_names:
        ckpt_path = checkpoint_root / name / "final.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing final checkpoint: {ckpt_path}")
        from src.models.model_factory import load_checkpoint_model
        model, _ = load_checkpoint_model(ckpt_path, device=device)
        outputs = collect_outputs(model, test_loader, device, bundle.primary_task)
        if y_reference is None:
            y_reference = outputs["labels"]
        elif not np.array_equal(y_reference, outputs["labels"]):
            raise RuntimeError("Model label order differs across held-out evaluation.")
        all_probs[name] = probabilities_from_logits(outputs["logits"])
        timing[name] = float(outputs["ms_per_image"])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Equal-weight average of uncalibrated class probabilities.
    stacked = np.stack([all_probs[name] for name in model_names], axis=0)
    all_probs["Equal-weight Soft Voting"] = stacked.mean(axis=0)
    timing["Equal-weight Soft Voting"] = sum(timing[n] for n in model_names)

    rows = []
    for name, probs in all_probs.items():
        metrics = compute_metrics(probs, y_reference, bundle.class_names)
        rows.append({
            "Model": name,
            **{key: metrics.get(key, float("nan")) for key in METRIC_KEYS},
            "inference_ms_per_image": timing[name],
            "n": int(metrics["n"]),
        })
        pred = probs.argmax(axis=1)
        per_class_table(y_reference, pred, bundle.class_names).to_csv(
            result_dir / f"{name.lower().replace(' ', '_').replace('-', '_')}_per_class.csv",
            index=False,
        )
        np.savez_compressed(
            result_dir / f"{name.lower().replace(' ', '_').replace('-', '_')}_predictions.npz",
            y_true=y_reference,
            probabilities=probs,
            predictions=pred,
            class_names=np.asarray(bundle.class_names),
        )

    table = pd.DataFrame(rows)
    table.to_csv(result_dir / "model_comparison.csv", index=False)
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/laryngeal.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--folds", nargs="+", choices=["1", "2", "3"], default=["1", "2", "3"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.epochs is not None and args.epochs < 1:
        ap.error("--epochs must be >= 1")

    cfg = load_config(args.config)
    cfg["data"]["dataset"] = "laryngeal"
    cfg["data"]["domain"] = "laryngeal"
    cfg["data"]["splits_dir"] = str(SOURCE_SPLITS)
    cfg["data"]["class_order"] = ["Le", "He", "HBv", "IPCL"]
    cfg["training"]["multitask"] = False
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.device:
        cfg["device"] = args.device
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False

    model_names = [canonical_name(n) for n in args.models]
    if len(set(model_names)) != len(model_names):
        ap.error("Duplicate model names after canonicalization.")

    folds = read_source_folds()
    device = get_device(cfg.get("device", "auto"))
    print(f"Device: {device}")
    print(f"Models: {', '.join(model_names)}")
    print(f"Fixed epochs per model/fold: {cfg['training']['epochs']}")
    print("No validation-based early stopping, calibration, or learned fusion.")

    combined_rows = []
    root_splits = PROJECT_ROOT / "data" / "splits" / "laryngeal_cv"
    root_checkpoints = PROJECT_ROOT / "checkpoints" / "laryngeal_cv"
    root_results = PROJECT_ROOT / "results" / "laryngeal_cv"

    for fold_number in args.folds:
        held_out = f"FOLD {fold_number}"
        print(f"\n{'=' * 18} HELD-OUT {held_out} {'=' * 18}")
        fold_split_dir = root_splits / f"fold{fold_number}"
        split_info = create_fold_splits(folds, held_out, fold_split_dir)

        fold_cfg = json.loads(json.dumps(cfg))
        fold_cfg["data"]["splits_dir"] = str(fold_split_dir)
        fold_cfg["data"]["cv_training_folds"] = split_info["training_folds"]
        fold_cfg["data"]["cv_held_out_fold"] = held_out
        fold_cfg["seed"] = args.seed + int(fold_number)

        # Build once: class weights are computed from this fold's training rows only.
        bundle = build_bundle_preserving_original_metadata(fold_cfg)
        if len(bundle.dfs["train"]) != 880 or len(bundle.dfs["val"]) != 0 or len(bundle.dfs["test"]) != 440:
            raise RuntimeError(
                f"Unexpected split sizes: train={len(bundle.dfs['train'])}, "
                f"val={len(bundle.dfs['val'])}, test={len(bundle.dfs['test'])}"
            )

        fold_ckpt_root = root_checkpoints / f"fold{fold_number}"
        for model_name in model_names:
            print(f"\nTraining {model_name} on {', '.join(split_info['training_folds'])}")
            train_one_model(
                fold_cfg, model_name, bundle, device,
                fold_ckpt_root / model_name,
                seed=args.seed + int(fold_number),
                verbose=not args.quiet,
            )

        fold_result_dir = root_results / f"fold{fold_number}"
        table = evaluate_fold(
            fold_cfg, model_names, bundle, device, fold_ckpt_root, fold_result_dir
        )
        table.insert(0, "held_out_fold", held_out)
        table.to_csv(fold_result_dir / "model_comparison.csv", index=False)
        print("\nFold results:")
        print(table.round(4).to_string(index=False))
        combined_rows.extend(table.to_dict(orient="records"))

        del bundle
        if device.type == "cuda":
            torch.cuda.empty_cache()

    combined_dir = root_results / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.DataFrame(combined_rows)
    combined.to_csv(combined_dir / "all_fold_results.csv", index=False)

    metric_cols = [c for c in METRIC_KEYS if c in combined.columns]
    summary = combined.groupby("Model")[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(combined_dir / "cross_validation_mean_std.csv", index=False)

    protocol = {
        "experiment": "laryngeal_three_fold_patient_group_cv",
        "folds_run": args.folds,
        "models": model_names,
        "epochs": int(cfg["training"]["epochs"]),
        "seed_base": args.seed,
        "device": str(device),
        "ensemble": "uncalibrated equal-weight mean of member softmax probabilities",
        "validation": "not used",
        "early_stopping": False,
        "temperature_scaling": False,
        "learned_weights": False,
        "gating": False,
        "stacking": False,
        "source_fold_sizes": {name: len(df) for name, df in folds.items()},
        "train_size_per_run": 880,
        "test_size_per_run": 440,
        "prior_exposure_note": (
            "Follow-up CV analysis after prior inspection of the original FOLD 3 test results; "
            "not a fully untouched or preregistered evaluation."
        ),
    }
    (combined_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("\nCross-validation summary (mean and standard deviation across completed folds):")
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved CV outputs under: {root_results}")
    print(f"Saved CV checkpoints under: {root_checkpoints}")
    print(f"Saved CV splits under: {root_splits}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
