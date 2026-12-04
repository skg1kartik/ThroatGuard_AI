"""Train one model safely on Windows."""
import argparse
import multiprocessing

import _bootstrap  # noqa: F401
from src.training.runner import run_training
from src.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--config", required=True)
    ap.add_argument("--multitask", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()

    ov = {}
    if a.dataset:
        ov.setdefault("data", {})["dataset"] = a.dataset
    if a.multitask:
        ov.setdefault("training", {})["multitask"] = True
    if a.epochs:
        ov.setdefault("training", {})["epochs"] = a.epochs
    if a.no_pretrained:
        ov.setdefault("model", {})["pretrained"] = False

    cfg = load_config(a.config, ov)

    if a.dataset == "domain":
        cfg["data"].update({
            "adapter": "domain",
            "domain": None,
            "label_column": "label",
            "splits_dir": "data/splits/domain",
            "class_order": ["oral", "laryngeal", "histopathology"]
        })

    print("Starting training...")
    print("Model:", a.model)
    print("Dataset:", cfg["data"].get("dataset"))
    print("Workers:", cfg["data"].get("num_workers", 0))
    print("Best checkpoint:", run_training(cfg, a.model))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
