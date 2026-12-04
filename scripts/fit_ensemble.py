"""Calibrate (temperature scaling), score, gate and optionally stack models of one pipeline - VALIDATION data only.
python scripts/fit_ensemble.py --pipeline oral [--config configs/ensemble.yaml]"""
import argparse

import _bootstrap  # noqa: F401
from src.ensemble.fit import fit_pipeline_ensemble
from src.utils.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--pipeline", required=True, choices=["oral", "laryngeal", "histopathology"])
ap.add_argument("--config", default="configs/ensemble.yaml")
a = ap.parse_args()
top = load_config(a.config)
pl = top["pipelines"][a.pipeline]
cfg = load_config(pl["config"], {"ensemble": top.get("ensemble", {}), "inference": top.get("inference", {})})
fit_pipeline_ensemble(cfg, pl["models"])
