"""Single-image inference: python scripts/infer.py --image path.jpg --domain oral [--config configs/ensemble.yaml]"""
import argparse
import json

import _bootstrap  # noqa: F401
from src.inference.pipeline import ThroatGuardPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--domain", default="auto", choices=["auto", "oral", "laryngeal", "histopathology"])
ap.add_argument("--config", default="configs/ensemble.yaml")
ap.add_argument("--no-explain", action="store_true")
a = ap.parse_args()
res = ThroatGuardPipeline.from_config(a.config).predict(a.image, a.domain, explain_result=not a.no_explain)
print(json.dumps(res, indent=2))
