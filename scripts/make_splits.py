"""Create patient-level splits from a manifest: python scripts/make_splits.py --config configs/oral.yaml [--force]"""
import argparse
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
from src.data.loaders import prepare_manifest_and_splits
from src.utils.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--force", action="store_true", help="overwrite existing splits")
a = ap.parse_args()
cfg = load_config(a.config)
if a.force and Path(cfg["data"]["splits_dir"]).exists():
    shutil.rmtree(cfg["data"]["splits_dir"])
splits, info = prepare_manifest_and_splits(cfg)
print(f"Splits written to {cfg['data']['splits_dir']}: {info}")
if not info.get("patient_level", False):
    print("WARNING: not all images have patient ids -> image-level split; leakage cannot be excluded.")
