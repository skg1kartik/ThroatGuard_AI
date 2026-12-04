"""Common backbone wrapper: model(x) -> logits, model.forward_features(x) -> pooled embedding."""
from __future__ import annotations

from typing import Dict, List, Optional

import timm
import torch
import torch.nn as nn


class BackboneClassifier(nn.Module):
    FAMILY = "cnn"             # efficientnet | convnext | swin | vit | beit
    DEFAULT_TIMM_NAME = ""

    def __init__(self, num_classes: int, pretrained: bool = True, drop_rate: float = 0.0,
                 image_size: int = 224, timm_name: Optional[str] = None):
        super().__init__()
        self.timm_name = timm_name or self.DEFAULT_TIMM_NAME
        kw = {}
        if self.FAMILY in {"vit", "beit", "swin"} and image_size != 224:
            kw["img_size"] = image_size
        self.backbone = timm.create_model(self.timm_name, pretrained=pretrained, num_classes=0, drop_rate=drop_rate, **kw)
        self.feature_dim = self.backbone.num_features
        self.classifier = nn.Linear(self.feature_dim, num_classes)
        self.heads: Optional[nn.ModuleDict] = None   # multi-task heads (see multitask.py)
        self.primary_task: Optional[str] = None
        self.image_size = image_size

    # ---- required interface
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def _head(self) -> nn.Module:
        return self.classifier if self.heads is None else self.heads[self.primary_task]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._head()(self.forward_features(x))

    def forward_with_features(self, x: torch.Tensor):
        f = self.forward_features(x)
        return self._head()(f), f

    def forward_all(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Logits for every task head (single-task models return {'label': logits})."""
        f = self.forward_features(x)
        if self.heads is None:
            return {"label": self.classifier(f)}
        return {t: h(f) for t, h in self.heads.items()}

    # ---- explainability metadata
    @property
    def explain_method(self) -> str:
        return "attention" if self.FAMILY in {"vit", "beit"} else "gradcam"

    @property
    def activation_layout(self) -> str:
        return "nhwc" if self.FAMILY == "swin" else "nchw"

    def gradcam_target_layer(self) -> nn.Module:
        b = self.backbone
        if self.FAMILY == "efficientnet":
            return b.bn2
        if self.FAMILY == "convnext":
            return b.stages[-1]
        if self.FAMILY == "swin":
            return b.layers[-1]
        raise ValueError(f"No Grad-CAM layer defined for family {self.FAMILY}")

    def attention_modules(self) -> List[nn.Module]:
        return [blk.attn for blk in self.backbone.blocks]
