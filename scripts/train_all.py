"""Train every model of every configured pipeline: python scripts/train_all.py --config configs/base.yaml [--full]
--full additionally fits the ensemble and evaluates. Pipelines whose dataset is not present are skipped."""
import argparse
import traceback
from pathlib import Path

import _bootstrap  # noqa: F401
from src.ensemble.fit import fit_pipeline_ensemble
from src.evaluation.runner import evaluate_pipeline
from src.training.runner import run_training
from src.utils.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
ap.add_argument("--only", nargs="*", help="subset of pipelines (oral laryngeal histopathology)")
ap.add_argument("--full", action="store_true")
ap.add_argument("--multitask", action="store_true")
a = ap.parse_args()
top = load_config(a.config)
for name, pl in top["pipelines"].items():
    if a.only and name not in a.only:
        continue
    ov = {"ensemble": top.get("ensemble", {}), "inference": top.get("inference", {})}
    if a.multitask and name == "histopathology":
        ov["training"] = {"multitask": True}
    cfg = load_config(pl["config"], ov)
    if not Path(cfg["data"]["root"]).exists():
        print(f"[skip] pipeline '{name}': dataset root {cfg['data']['root']} not found")
        continue
    failed = []
    for m in pl["models"]:
        print(f"\n=== {name}: training {m} ===")
        try:
            run_training(cfg, m)
        except Exception:  # noqa: BLE001
            failed.append(m)
            traceback.print_exc()
    if failed:
        print(f"[incomplete] {name}: failed models: {', '.join(failed)}")
        print("[skip] ensemble/evaluation is not run: complete all configured individual models first.")
        continue
    if a.full:
        # Require every configured backbone; never publish a partial ensemble as the full experiment.
        cfg.setdefault("ensemble", {})["require_all_models"] = True
        fit_pipeline_ensemble(cfg, pl["models"])
        evaluate_pipeline(cfg)
