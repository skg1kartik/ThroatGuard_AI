"""Ensemble strategies on calibrated member probabilities (N, M, C): validation-weighted, gated, stacked."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from ..evaluation.metrics import compute_metrics
from .calibration import nll, softmax_np
from .gating import GatingNetwork, build_gating_features, fuse


def score_models(cal_probs: np.ndarray, labels: np.ndarray, names: List[str], class_names: List[str]) -> Dict[str, Dict[str, float]]:
    """Validation-based scoring of every (calibrated) member. Training accuracy is never used."""
    out = {}
    for i, n in enumerate(names):
        m = compute_metrics(cal_probs[:, i], labels, class_names)
        out[n] = {"nll": nll(cal_probs[:, i], labels), "balanced_accuracy": m["balanced_accuracy"], "ece": m["ece"], "accuracy": m["accuracy"]}
    return out


def static_weights_from_scores(scores: Dict[str, Dict[str, float]], names: List[str], temperature: float = 0.5) -> Dict[str, float]:
    """w_i = softmax(-NLL_i / tau): better-calibrated/more-accurate members (lower validation NLL) get more weight."""
    z = -np.array([scores[n]["nll"] for n in names]) / max(temperature, 1e-6)
    w = softmax_np(z[None])[0]
    return {n: float(v) for n, v in zip(names, w)}


def weighted_fusion(cal_probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """cal_probs (N,M,C), weights (M,) or (N,M) -> (N,C)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 1:
        w = np.broadcast_to(w, cal_probs.shape[:2])
    w = w / w.sum(-1, keepdims=True)
    return np.einsum("nm,nmc->nc", w, cal_probs)


def gating_weights(net: GatingNetwork, cal_probs: np.ndarray, embedding: Optional[np.ndarray] = None, mode: str = "probs") -> np.ndarray:
    feats = torch.tensor(build_gating_features(cal_probs, embedding, mode), dtype=torch.float32)
    with torch.no_grad():
        return net.eval()(feats).numpy()


def gated_fusion(net: GatingNetwork, cal_probs: np.ndarray, embedding=None, mode: str = "probs"):
    w = gating_weights(net, cal_probs, embedding, mode)
    return weighted_fusion(cal_probs, w), w


# ---------------------------------------------------------------- stacking (multinomial logistic regression)
def fit_stacking(cal_probs: np.ndarray, labels: np.ndarray, n_classes: int, split: str = "val") -> Dict[str, np.ndarray]:
    from sklearn.linear_model import LogisticRegression
    from .calibration import assert_not_test
    assert_not_test(split)
    X = np.log(np.clip(cal_probs, 1e-6, 1)).reshape(len(cal_probs), -1)
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(X, labels)
    return {"coef": clf.coef_, "intercept": clf.intercept_, "classes": clf.classes_, "n_classes": np.array(n_classes)}


def stacking_predict(art: Dict[str, np.ndarray], cal_probs: np.ndarray) -> np.ndarray:
    X = np.log(np.clip(cal_probs, 1e-6, 1)).reshape(len(cal_probs), -1)
    z = X @ art["coef"].T + art["intercept"]
    p = 1 / (1 + np.exp(-z)) if art["coef"].shape[0] == 1 else softmax_np(z)
    if art["coef"].shape[0] == 1:
        p = np.concatenate([1 - p, p], axis=1)
    out = np.zeros((len(X), int(art["n_classes"])))
    out[:, art["classes"].astype(int)] = p
    return out / out.sum(1, keepdims=True)
