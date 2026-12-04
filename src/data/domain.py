"""Image-domain classifier: oral | laryngeal | histopathology | unknown.

No pretend-accuracy: in `manual` mode (default) the classifier returns "unknown" and the user must select
the domain. In `model` mode a checkpoint trained with `scripts/train_model.py --dataset domain` is used and
low-confidence predictions are reported as "unknown".
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
from PIL import Image

DOMAINS = ("oral", "laryngeal", "histopathology")


class DomainClassifier:
    def __init__(self, mode: str = "manual", checkpoint: Optional[str] = None, threshold: float = 0.80, device: str = "cpu"):
        self.mode, self.threshold, self.device = mode, threshold, torch.device(device)
        self.model, self.spec, self.classes, self.reason = None, None, None, ""
        if mode == "model":
            ckpt = Path(checkpoint) if checkpoint else None
            if ckpt is None or not ckpt.exists():
                self.reason = f"domain checkpoint not found ({checkpoint}); select the domain manually"
            else:
                from ..models.model_factory import load_checkpoint_model
                self.model, meta = load_checkpoint_model(ckpt, self.device)
                self.spec, self.classes = meta["preprocessing"], meta["class_names"]
        elif mode != "manual":
            raise ValueError("domain classifier mode must be 'manual' or 'model'")
        else:
            self.reason = "automatic domain detection disabled (manual mode); select the domain explicitly"

    @property
    def available(self) -> bool:
        return self.model is not None

    @torch.no_grad()
    def predict(self, image: Image.Image) -> Tuple[str, Optional[float]]:
        if not self.available:
            return "unknown", None
        from .preprocessing import build_eval_transform
        x = build_eval_transform(self.spec)(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=-1)[0]
        conf, idx = probs.max(0)
        label = self.classes[int(idx)]
        if float(conf) < self.threshold or label not in DOMAINS:
            return "unknown", float(conf)
        return label, float(conf)
