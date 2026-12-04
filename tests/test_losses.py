import numpy as np
import pytest
import torch
import torch.nn as nn

from src.training.losses import (BinaryCrossEntropyLoss, DiceLoss, FocalLoss, MultiTaskLoss, build_loss, compute_class_weights)


def test_class_weights_train_only():
    w = compute_class_weights(np.array([0] * 90 + [1] * 10), 2, split="train")
    assert w[1] > w[0]
    for bad in ("val", "test"):
        with pytest.raises(ValueError):
            compute_class_weights(np.array([0, 1]), 2, split=bad)


def test_losses_finite_and_focal_le_ce():
    logits, y = torch.randn(16, 3), torch.randint(0, 3, (16,))
    ce = nn.CrossEntropyLoss()(logits, y)
    fl = FocalLoss(2.0)(logits, y)
    assert torch.isfinite(fl) and fl <= ce + 1e-6
    assert torch.isfinite(BinaryCrossEntropyLoss()(torch.randn(8, 2), torch.randint(0, 2, (8,))))
    assert 0 <= float(DiceLoss()(torch.randn(2, 3, 8, 8), torch.randint(0, 3, (2, 8, 8)))) <= 1
    for n in ("ce", "weighted_ce", "focal", "bce"):
        build_loss(n, torch.ones(3))


def test_multitask_masking():
    loss = MultiTaskLoss({"A": nn.CrossEntropyLoss(), "B": nn.CrossEntropyLoss()}, {"A": 1.0, "B": 2.0})
    out = {"A": torch.randn(4, 3, requires_grad=True), "B": torch.randn(4, 2, requires_grad=True)}
    tg = {"A": torch.tensor([0, 1, 2, 0]), "B": torch.tensor([-1, -1, -1, -1])}     # B fully unlabelled
    total, parts = loss(out, tg)
    total.backward()
    assert "B" not in parts and out["B"].grad is None and out["A"].grad is not None
    total2, parts2 = loss(out, {"A": torch.full((4,), -1), "B": torch.full((4,), -1)})   # nothing labelled
    assert float(total2) == 0.0 and parts2 == {}
