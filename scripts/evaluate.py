"""Evaluate models + ensembles. python scripts/evaluate.py --pipeline oral [--config configs/ensemble.yaml]"""
import argparse

import _bootstrap  # noqa: F401
from src.evaluation.runner import evaluate_pipeline
from src.utils.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--pipeline", required=True, choices=["oral", "laryngeal", "histopathology"])
ap.add_argument("--config", default="configs/ensemble.yaml")
a = ap.parse_args()
top = load_config(a.config)
cfg = load_config(top["pipelines"][a.pipeline]["config"], {"ensemble": top.get("ensemble", {})})
evaluate_pipeline(cfg)
