"""Evaluate single models + ensembles on val and test; produce comparison tables, plots, best-VALIDATED model."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from ..data.loaders import build_data_bundle
from ..ensemble.calibration import plot_reliability_diagram, softmax_np
from ..ensemble.ensemble import gated_fusion, stacking_predict, weighted_fusion
from ..ensemble.fit import artifact_path, load_member_models
from ..ensemble.gating import GatingNetwork
from ..utils.config import get_device
from .metrics import compute_metrics, per_class_table
from .plots import plot_confusion_matrix, plot_pr, plot_roc

COLS = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced Accuracy", "sensitivity": "Sensitivity", "specificity": "Specificity",
        "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "mcc": "MCC",
        "ece": "ECE", "brier": "Brier Score"}


def load_ensemble_artifact(cfg):
    return torch.load(artifact_path(cfg), map_location="cpu", weights_only=False)


def _member_probs(art, outs, names):
    return np.stack([softmax_np(outs[n]["logits"], art["temperatures"][n]) for n in names], axis=1)


def evaluate_pipeline(cfg: Dict[str, Any], verbose: bool = True) -> Dict[str, Any]:
    device = get_device(cfg.get("device", "auto"))
    art = load_ensemble_artifact(cfg)
    names, ds = art["model_names"], cfg["data"]["dataset"]
    bundle = build_data_bundle(cfg, multitask=False, for_training=False)
    from ..evaluation.predict import collect_outputs
    models = load_member_models(cfg, names, device)
    emb = art["embedding_model"]
    gating = None
    if "gating" in art:
        g = art["gating"]
        gating = GatingNetwork(g["in_dim"], g["n_models"], g["hidden"])
        gating.load_state_dict(g["state"])
    tables: Dict[str, pd.DataFrame] = {}
    probs_store: Dict[str, Dict[str, Any]] = {}
    for split in ("val", "test"):
        outs = {n: collect_outputs(models[n], bundle.loaders[split], device, bundle.primary_task, want_features=(n == emb)) for n in names}
        y = outs[names[0]]["labels"]
        cal = _member_probs(art, outs, names)
        rows, store = [], {}
        total_ms = sum(outs[n]["ms_per_image"] for n in names)
        for i, n in enumerate(names):
            store[n] = (cal[:, i], outs[n]["ms_per_image"])
        # Equal-weight soft voting is a transparent baseline alongside learned fusion.
        store["Soft Voting"] = (weighted_fusion(cal, np.ones(len(names), dtype=float)), total_ms)
        store["Weighted Ensemble"] = (weighted_fusion(cal, np.array([art["static_weights"][n] for n in names])), total_ms)
        if gating is not None:
            # This is the project's input-adaptive, sample-dependent ensemble.
            store["Adaptive Ensemble"] = (gated_fusion(gating, cal, outs[emb]["features"], art["feature_mode"])[0], total_ms)
        if "stacking" in art:
            store["Stacking Ensemble"] = (stacking_predict(art["stacking"], cal), total_ms)
        for name, (p, ms) in store.items():
            m = compute_metrics(p, y, art["class_names"])
            rows.append({"Model": name, **{v: m[k] for k, v in COLS.items()}, "Inference time (ms/img)": ms, "n": m["n"]})
        tables[split] = pd.DataFrame(rows)
        probs_store[split] = {"y": y, "store": store}

    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    tables["val"].to_csv(f"results/metrics/{ds}_val_model_comparison.csv", index=False)
    tables["test"].to_csv(f"results/metrics/{ds}_test_model_comparison.csv", index=False)
    # A paper/dashboard-friendly comparison export with individual models and all ensemble baselines.
    comparison_dir = Path("results/comparison")
    comparison_dir.mkdir(parents=True, exist_ok=True)
    tables["test"].to_csv(comparison_dir / f"{ds}_individual_vs_ensemble_test.csv", index=False)
    tables["val"].to_csv(comparison_dir / f"{ds}_individual_vs_ensemble_validation.csv", index=False)
    with open(comparison_dir / f"{ds}_comparison_readme.txt", "w", encoding="utf-8") as f:
        f.write("Rows with individual backbone names are standalone model results.\n")
        f.write("Adaptive Ensemble is the sample-dependent gating model fitted on validation data.\n")
        f.write("Soft Voting and Weighted Ensemble are non-adaptive ensemble baselines.\n")
        f.write("Use TEST results for final reporting; validation results are for model selection.\n")
    # Compact visual comparison for the research report and dashboard exports.
    try:
        import matplotlib.pyplot as plt
        metric_names = ["Accuracy", "Balanced Accuracy", "F1"]
        chart = tables["test"].set_index("Model")
        ax = chart[metric_names].plot(kind="bar", figsize=(12, 6), ylim=(0, 1), rot=25)
        ax.set_ylabel("Score")
        ax.set_title(f"{ds}: individual models vs ensemble (held-out test set)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(comparison_dir / f"{ds}_test_metrics_comparison.png", dpi=180)
        plt.close()
    except Exception as exc:  # plotting must not invalidate numerical evaluation
        print(f"[warn] comparison chart could not be created: {exc}")

    # best VALIDATED model - selected strictly on the validation table
    crit = cfg.get("ensemble", {}).get("selection_metric", "balanced_accuracy")
    col = COLS[crit]
    v = tables["val"].sort_values([col, "ECE"], ascending=[False, True]).reset_index(drop=True)
    best = v.loc[0, "Model"]
    sel = {"best_validated_model": best, "selection_split": "val", "criterion": crit, "val_value": float(v.loc[0, col]),
           "note": "Ensembles are fitted on the validation split, so their validation scores are optimistic; "
                   "confirm on the untouched test table."}
    with open(f"results/metrics/{ds}_best_validated.json", "w") as f:
        json.dump(sel, f, indent=2)

    # test-set diagnostics (reporting only)
    y, store = probs_store["test"]["y"], probs_store["test"]["store"]
    cn = art["class_names"]
    for name, (p, _) in store.items():
        tag = f"{ds}_{name.replace(' ', '_')}"
        plot_confusion_matrix(y, p.argmax(1), cn, f"results/confusion_matrices/{tag}.png", name)
        plot_roc(y, p, cn, f"results/roc_curves/{tag}_roc.png", name)
        plot_pr(y, p, cn, f"results/roc_curves/{tag}_pr.png", name)
        plot_reliability_diagram(p, y, f"results/calibration/{tag}_test.png", f"{name} (test)")
        per_class_table(y, p.argmax(1), cn).to_csv(f"results/metrics/{tag}_per_class.csv", index=False)
    if verbose:
        print("\nVALIDATION comparison (model selection):\n", tables["val"].round(4).to_string(index=False))
        print("\nTEST comparison (reporting only):\n", tables["test"].round(4).to_string(index=False))
        print(f"\nBest VALIDATED model: {best} (by validation {crit})")
    return {"val": tables["val"], "test": tables["test"], "selection": sel}
