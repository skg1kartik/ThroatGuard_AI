"""End-to-end smoke test on SYNTHETIC data (random-noise images - meaningless clinically, only checks the plumbing).

python scripts/smoke_test.py
Creates a temp dataset, trains tiny models 1 epoch, fits ensemble, evaluates, runs inference, checks probabilities.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
from src.utils.synthetic import make_synthetic_cfg, make_synthetic_folder_dataset


def main():
    from src.ensemble.fit import fit_pipeline_ensemble
    from src.evaluation.runner import evaluate_pipeline
    from src.inference.pipeline import ThroatGuardPipeline
    from src.training.runner import run_training

    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            img_root = make_synthetic_folder_dataset(Path(tmp) / "raw")
            cfg = make_synthetic_cfg(img_root, tmp)
            models = ["convnext", "vit", "efficientnet"]
            for m in models:
                run_training(cfg, m, verbose=False)
            fit_pipeline_ensemble(cfg, models, verbose=False)
            res = evaluate_pipeline(cfg, verbose=False)
            import numpy as np
            pipe = ThroatGuardPipeline(cfg, "cpu")
            sample = next(img_root.rglob("*.png"))
            out = pipe.predict(str(sample), "oral", output_dir=str(Path(tmp) / "expl"))
            print(json.dumps({k: out[k] for k in ("domain", "prediction", "confidence", "uncertain", "models", "model_weights", "explanation_path")}, indent=1))
            assert abs(sum(out["class_probabilities"].values()) - 1.0) < 1e-5 and abs(sum(out["model_weights"].values()) - 1.0) < 1e-5
            assert Path(out["explanation_path"]).exists()
            print("val table:\n", res["val"].round(3).to_string(index=False))
            print("best validated:", res["selection"]["best_validated_model"])
        finally:
            os.chdir(cwd)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
