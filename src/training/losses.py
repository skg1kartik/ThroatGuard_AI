"""Loss functions: CE, weighted CE, focal, BCE, Dice, masked multi-task loss, class weights."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _assert_train_split(split: str) -> None:
    if split.lower() != "train":
        raise ValueError(f"Class weights must be computed from the TRAIN split only (got '{split}').")


def compute_class_weights(labels: np.ndarray, num_classes: int, split: str = "train") -> torch.Tensor:
    """Balanced inverse-frequency weights (mean ~1). Only valid for the training split."""
    _assert_train_split(split)
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(np.float64)
    w = np.zeros(num_classes)
    nz = counts > 0
    w[nz] = counts.sum() / (nz.sum() * counts[nz])
    w[~nz] = w[nz].mean() if nz.any() else 1.0
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None, reduction: str = "mean"):
        super().__init__()
        self.gamma, self.reduction = gamma, reduction
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(logp, target, reduction="none")
        pt = torch.exp(-nll)
        loss = (1 - pt) ** self.gamma * F.nll_loss(logp, target, weight=self.weight, reduction="none")
        return loss.mean() if self.reduction == "mean" else loss.sum() if self.reduction == "sum" else loss


class BinaryCrossEntropyLoss(nn.Module):
    """BCE-with-logits for binary tasks. Accepts 1-logit (B,)/(B,1) or 2-logit (B,2) outputs (logit = z1 - z0)."""
    def __init__(self, pos_weight: Optional[float] = None):
        super().__init__()
        self.register_buffer("pos_weight", None if pos_weight is None else torch.tensor([pos_weight]))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        z = logits[:, 1] - logits[:, 0] if logits.ndim == 2 and logits.shape[1] == 2 else logits.reshape(-1)
        return F.binary_cross_entropy_with_logits(z, target.float(), pos_weight=self.pos_weight)


class DiceLoss(nn.Module):
    """Soft Dice for segmentation: logits (B,C,H,W), target (B,H,W) long. Used only where masks exist."""
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = torch.softmax(logits, dim=1)
        oh = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
        inter = (p * oh).sum((0, 2, 3))
        denom = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
        return 1 - ((2 * inter + self.eps) / (denom + self.eps)).mean()


def build_loss(name: str, class_weights: Optional[torch.Tensor] = None, gamma: float = 2.0,
               label_smoothing: float = 0.0, device="cpu") -> nn.Module:
    w = class_weights.to(device) if class_weights is not None else None
    name = name.lower()
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(gamma, w)
    if name in {"bce", "binary_ce"}:
        return BinaryCrossEntropyLoss()
    raise KeyError(f"Unknown loss {name}")


class MultiTaskLoss(nn.Module):
    """Weighted sum of per-task losses with MASKING: samples whose label is -1 are ignored for that task and
    tasks with no labelled sample in the batch contribute nothing (no fabricated labels)."""

    def __init__(self, task_losses: Dict[str, nn.Module], task_weights: Optional[Dict[str, float]] = None):
        super().__init__()
        self.task_losses = nn.ModuleDict(task_losses)
        self.task_weights = task_weights or {}

    def forward(self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        total, parts = None, {}
        for t, logits in outputs.items():
            if t not in self.task_losses or t not in targets:
                continue
            mask = targets[t] >= 0
            if mask.sum() == 0:
                continue
            l = self.task_losses[t](logits[mask], targets[t][mask]) * self.task_weights.get(t, 1.0)
            parts[t] = float(l.detach())
            total = l if total is None else total + l
        if total is None:
            total = next(iter(outputs.values())).sum() * 0.0
        return total, parts
