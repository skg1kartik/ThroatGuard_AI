"""Learned gating network: image-derived features -> softmax weights over ensemble members."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..data.splits import group_holdout
from .calibration import assert_not_test


def build_gating_features(probs: np.ndarray, embedding: Optional[np.ndarray] = None, mode: str = "probs") -> np.ndarray:
    """probs: (N, M, C) calibrated probabilities.
    mode 'probs': flattened member probabilities + per-member entropy + member disagreement (cheap, image-conditioned).
    mode 'embedding': L2-normalised pooled embedding of a designated backbone (image representation)."""
    if mode == "embedding":
        if embedding is None:
            raise ValueError("feature_mode='embedding' requires embeddings")
        e = np.asarray(embedding, dtype=np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
    p = np.asarray(probs, dtype=np.float32)
    ent = -(p * np.log(np.clip(p, 1e-8, 1))).sum(-1)                  # (N, M)
    disagreement = p.std(axis=1).mean(-1, keepdims=True)              # (N, 1)
    return np.concatenate([p.reshape(len(p), -1), ent, disagreement], axis=1)


class GatingNetwork(nn.Module):
    def __init__(self, in_dim: int, n_models: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.in_dim, self.n_models, self.hidden = in_dim, n_models, hidden
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_models))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Returns softmax-normalised weights (B, M) summing to 1."""
        return torch.softmax(self.net((feats - self.feat_mean) / self.feat_std), dim=-1)


def fuse(weights: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """sum_i w_i * p_i : weights (B,M), probs (B,M,C) -> (B,C)."""
    return torch.einsum("bm,bmc->bc", weights, probs)


def fit_gating(feats: np.ndarray, probs: np.ndarray, labels: np.ndarray, groups: Optional[Sequence] = None,
               hidden: int = 64, dropout: float = 0.1, epochs: int = 300, lr: float = 5e-3, weight_decay: float = 1e-2,
               uniform_reg: float = 0.05, patience: int = 30, holdout_fraction: float = 0.2, seed: int = 42,
               split: str = "val") -> Tuple[GatingNetwork, List[Dict[str, float]]]:
    """Train the gate on VALIDATION outputs by minimising NLL of the fused probability, with a KL(w||uniform)
    regulariser. Early stopping uses an internal, group-aware hold-out of the validation set."""
    assert_not_test(split)
    torch.manual_seed(seed)
    N, M = probs.shape[:2]
    F_ = torch.tensor(feats, dtype=torch.float32)
    P = torch.tensor(probs, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    net = GatingNetwork(F_.shape[1], M, hidden, dropout)
    if N >= 20:
        g = groups if groups is not None else list(range(N))
        tr, ho = group_holdout(g, holdout_fraction, seed)
    else:
        tr, ho = np.arange(N), np.array([], dtype=int)
    net.feat_mean.copy_(F_[tr].mean(0))
    net.feat_std.copy_(F_[tr].std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    def loss_on(idx):
        w = net(F_[idx])
        fused = fuse(w, P[idx]).clamp_min(1e-8)
        nll_ = -torch.log(fused[torch.arange(len(idx)), y[idx]]).mean()
        kl = (w * (torch.log(w.clamp_min(1e-8)) + np.log(M))).sum(-1).mean()
        return nll_ + uniform_reg * kl, nll_

    hist, best, best_state, bad = [], float("inf"), None, 0
    tr_t, ho_t = torch.tensor(tr), torch.tensor(ho)
    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        l, _ = loss_on(tr_t)
        l.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            monitor = float(loss_on(ho_t)[1]) if len(ho) else float(l)
        hist.append({"epoch": ep, "train_loss": float(l.detach()), "holdout_nll": monitor})
        if monitor < best - 1e-5:
            best, bad = monitor, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if len(ho) and bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net.eval(), hist
