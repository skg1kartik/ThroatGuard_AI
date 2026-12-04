import numpy as np
import pytest
import torch

from src.ensemble.calibration import (brier_score, expected_calibration_error, fit_temperature, softmax_np, assert_not_test)
from src.ensemble.ensemble import (fit_stacking, static_weights_from_scores, stacking_predict, weighted_fusion, score_models)
from src.ensemble.gating import GatingNetwork, build_gating_features, fit_gating, fuse
from src.evaluation.metrics import compute_metrics


def _overconfident(n=600, K=3, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, K, n)
    logits = rng.randn(n, K) * 2
    noisy = rng.rand(n) < 0.7                              # 70% accurate
    logits[np.arange(n)[noisy], y[noisy]] += 4
    return logits * 4, y                                   # inflate -> overconfident


def test_softmax_normalised():
    p = softmax_np(np.random.randn(10, 5) * 50)
    assert np.allclose(p.sum(1), 1) and (p >= 0).all()


def test_temperature_scaling_improves_ece_and_forbids_test():
    logits, y = _overconfident()
    T = fit_temperature(logits, y, split="val")
    assert T > 1
    assert expected_calibration_error(softmax_np(logits, T), y) < expected_calibration_error(softmax_np(logits), y)
    with pytest.raises(ValueError):
        fit_temperature(logits, y, split="test")
    with pytest.raises(ValueError):
        assert_not_test("test_set")


def test_brier_ece_ranges():
    p = np.eye(3)[[0, 1, 2, 0]]
    y = np.array([0, 1, 2, 0])
    assert brier_score(p, y) == 0 and expected_calibration_error(p, y) == 0
    assert 0 <= brier_score(softmax_np(np.random.randn(20, 3)), np.random.randint(0, 3, 20)) <= 2


def test_weighted_ensemble_and_static_weights():
    cal = np.random.dirichlet(np.ones(3), size=(10, 4))      # (N, M, C)
    w = np.array([0.1, 0.2, 0.3, 0.4])
    f = weighted_fusion(cal, w)
    assert np.allclose(f.sum(1), 1) and np.allclose(f, np.einsum("m,nmc->nc", w, cal))
    sw = static_weights_from_scores({"a": {"nll": 0.3}, "b": {"nll": 0.9}}, ["a", "b"], 0.5)
    assert abs(sum(sw.values()) - 1) < 1e-9 and sw["a"] > sw["b"]


def test_gating_weights_softmax_and_fusion_sums_to_one():
    net = GatingNetwork(10, 4)
    w = net(torch.randn(6, 10))
    assert torch.allclose(w.sum(-1), torch.ones(6), atol=1e-6) and (w >= 0).all()
    P = torch.softmax(torch.randn(6, 4, 3), -1)
    assert torch.allclose(fuse(w, P).sum(-1), torch.ones(6), atol=1e-5)


def test_gating_learns_to_prefer_good_model():
    rng = np.random.RandomState(0)
    N, K = 300, 3
    y = rng.randint(0, K, N)
    good = np.eye(K)[y] * 0.9 + 0.05                         # confident & right
    bad = np.eye(K)[rng.randint(0, K, N)] * 0.9 + 0.05        # confident & random
    cal = np.stack([good, bad], 1)
    net, hist = fit_gating(build_gating_features(cal), cal, y, groups=list(range(N)), epochs=200, seed=0)
    w = net(torch.tensor(build_gating_features(cal))).detach().numpy()
    assert w[:, 0].mean() > w[:, 1].mean()
    with pytest.raises(ValueError):
        fit_gating(build_gating_features(cal), cal, y, split="test")


def test_stacking_probabilities():
    rng = np.random.RandomState(1)
    y = rng.randint(0, 3, 200)
    cal = np.stack([np.eye(3)[y] * 0.7 + 0.1, rng.dirichlet(np.ones(3), 200)], 1)
    art = fit_stacking(cal, y, 3)
    p = stacking_predict(art, cal)
    assert np.allclose(p.sum(1), 1) and (p.argmax(1) == y).mean() > 0.9


def test_metrics_binary_and_multiclass():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([[.9, .1], [.8, .2], [.2, .8], [.4, .6], [.3, .7], [.6, .4]])
    m = compute_metrics(p, y, ["neg", "pos"])
    assert m["accuracy"] == 1 and m["sensitivity"] == 1 and m["specificity"] == 1 and m["roc_auc"] == 1
    mp = compute_metrics(softmax_np(np.random.randn(30, 3)), np.random.randint(0, 3, 30), ["a", "b", "c"])
    assert all(k in mp for k in ("balanced_accuracy", "mcc", "pr_auc", "ece", "brier"))
