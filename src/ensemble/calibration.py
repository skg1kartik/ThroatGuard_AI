"""Temperature scaling and calibration metrics (ECE, Brier, reliability diagram).

Calibration may only be fitted on VALIDATION data - passing split='test' raises.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def assert_not_test(split: str) -> None:
    if str(split).lower().startswith("test"):
        raise ValueError("Calibration / ensemble fitting on the TEST split is forbidden (data leakage). Use validation data.")


def softmax_np(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, split: str = "val", max_iter: int = 100) -> float:
    """Fit a single temperature T>0 minimising NLL of softmax(logits/T) on validation data."""
    assert_not_test(split)
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp().clamp(0.05, 20.0), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0))


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p).mean())


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score: mean over samples of sum_k (p_k - y_k)^2."""
    oh = np.eye(probs.shape[1])[labels]
    return float(((probs - oh) ** 2).sum(axis=1).mean())


def reliability_curve(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    acc, cf, cnt = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    for b in range(n_bins):
        m = idx == b
        cnt[b] = m.sum()
        if m.any():
            acc[b], cf[b] = correct[m].mean(), conf[m].mean()
    return acc, cf, cnt


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    acc, cf, cnt = reliability_curve(probs, labels, n_bins)
    return float((cnt / max(cnt.sum(), 1) * np.abs(acc - cf)).sum())


def plot_reliability_diagram(probs: np.ndarray, labels: np.ndarray, path: str | Path, title: str = "", n_bins: int = 15) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    acc, cf, cnt = reliability_curve(probs, labels, n_bins)
    centers = (np.arange(n_bins) + 0.5) / n_bins
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.bar(centers, acc, width=1 / n_bins, alpha=0.6, edgecolor="k", label="accuracy")
    ax.plot([0, 1], [0, 1], "r--", label="perfect")
    ax.set(xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1),
           title=f"{title}\nECE={expected_calibration_error(probs, labels, n_bins):.3f}")
    ax.legend()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
