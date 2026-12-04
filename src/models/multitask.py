"""Shared-encoder multi-task model. Heads exist only for tasks that have labels."""
from __future__ import annotations

from typing import Dict, List

import torch.nn as nn

from .base import BackboneClassifier


def enable_multitask(model: BackboneClassifier, task_classes: Dict[str, List[str]], primary_task: str) -> BackboneClassifier:
    """Replace the single head with one linear head per task (shared encoder). model(x) -> primary-task logits;
    model.forward_all(x) -> {task: logits}."""
    if primary_task not in task_classes:
        raise KeyError(f"primary task {primary_task} not in {list(task_classes)}")
    model.heads = nn.ModuleDict({t: nn.Linear(model.feature_dim, len(c)) for t, c in task_classes.items()})
    model.primary_task = primary_task
    del model.classifier
    return model
