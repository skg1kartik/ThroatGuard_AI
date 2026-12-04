import json
from pathlib import Path

import numpy as np
import pytest

from src.ensemble.fit import fit_pipeline_ensemble
from src.evaluation.runner import evaluate_pipeline
from src.inference.pipeline import CheckpointNotFoundError, ThroatGuardPipeline, UNCERTAIN_LABEL
from src.training.runner import run_training

MODELS = ["convnext", "vit", "efficientnet"]


@pytest.fixture()
def trained(synth):
    root, cfg = synth
    for m in MODELS:
        run_training(cfg, m, verbose=False)
    fit_pipeline_ensemble(cfg, MODELS, verbose=False)
    return root, cfg


def test_end_to_end_inference_and_evaluation(trained, tmp_path):
    root, cfg = trained
    pipe = ThroatGuardPipeline(cfg, "cpu")
    img = str(next(root.rglob("*.png")))
    res = pipe.predict(img, "oral", output_dir=str(tmp_path / "x"))
    for key in ("domain", "prediction", "confidence", "uncertain", "models", "model_weights", "explanation_path", "disclaimer"):
        assert key in res
    assert set(res["models"]) == set(MODELS)
    assert abs(sum(res["class_probabilities"].values()) - 1) < 1e-5 and abs(sum(res["model_weights"].values()) - 1) < 1e-5
    assert Path(res["explanation_path"]).exists()
    assert "qualified clinician" in res["display_text"] and "You have cancer" not in json.dumps(res)
    ev = evaluate_pipeline(cfg, verbose=False)
    assert {"Adaptive Ensemble", "Weighted Ensemble", "Soft Voting", "Stacking Ensemble"} <= set(ev["test"]["Model"])
    assert ev["selection"]["selection_split"] == "val"
    for f in ("results/metrics", "results/confusion_matrices", "results/roc_curves", "results/calibration"):
        assert any(Path(f).iterdir())


def test_uncertainty_threshold_refers_to_expert(trained):
    root, cfg = trained
    cfg["inference"]["uncertainty_threshold"] = 1.01          # nothing can reach it
    res = ThroatGuardPipeline(cfg, "cpu").predict(str(next(root.rglob("*.png"))), "oral", explain_result=False)
    assert res["uncertain"] and res["prediction"] == UNCERTAIN_LABEL
    assert "insufficient" in res["display_text"]


@pytest.mark.parametrize("method", ["gating", "weighted", "stacking"])
def test_ensemble_methods(trained, method):
    root, cfg = trained
    cfg["inference"]["ensemble_method"] = method
    res = ThroatGuardPipeline(cfg, "cpu").predict(str(next(root.rglob("*.png"))), "oral", explain_result=False)
    assert abs(sum(res["class_probabilities"].values()) - 1) < 1e-5


def test_unknown_domain_never_fabricated(synth):
    root, cfg = synth
    res = ThroatGuardPipeline(cfg, "cpu").predict(str(next(root.rglob("*.png"))), "auto")
    assert res["domain"] == "unknown" and res["models"] == {}


def test_missing_checkpoints_raise_clear_error(synth):
    root, cfg = synth
    with pytest.raises(CheckpointNotFoundError):
        ThroatGuardPipeline(cfg, "cpu").predict(str(next(root.rglob("*.png"))), "oral")


def test_corrupted_image_rejected(synth, tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"junk")
    with pytest.raises(ValueError):
        ThroatGuardPipeline(synth[1], "cpu").predict(str(bad), "oral")


def test_multitask_training_runs(synth):
    import pandas as pd
    root, cfg = synth
    from src.data.datasets import build_and_save_manifest
    df = build_and_save_manifest(cfg["data"])
    df["AUX"] = np.where(np.arange(len(df)) % 2 == 0, df["label"], None)     # partially labelled auxiliary task
    df.to_csv(cfg["data"]["manifest"], index=False)
    cfg["data"]["tasks"] = ["label", "AUX"]
    cfg["training"].update({"multitask": True, "epochs": 1})
    best = run_training(cfg, "convnext", verbose=False)
    import torch
    ck = torch.load(best, weights_only=False)
    assert set(ck["task_classes"]) == {"label", "AUX"}


def test_streamlit_app_imports():
    import importlib
    assert hasattr(importlib.import_module("app.app"), "main")
