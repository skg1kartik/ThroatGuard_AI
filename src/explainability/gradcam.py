"""Grad-CAM for CNN-like backbones (EfficientNet, ConvNeXt) and for Swin (last-stage token map, NHWC)."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module, layout: str = "nchw"):
        self.model, self.layer, self.layout = model, layer, layout

    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None) -> Tuple[np.ndarray, int]:
        store = {}

        def fwd_hook(_m, _i, out):
            store["a"] = out
            out.register_hook(lambda g: store.__setitem__("g", g))

        h = self.layer.register_forward_hook(fwd_hook)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad():
                x = x.detach().requires_grad_(True)
                logits = self.model(x)
                idx = int(logits[0].argmax()) if class_idx is None else int(class_idx)
                self.model.zero_grad(set_to_none=True)
                logits[0, idx].backward()
        finally:
            h.remove()
            self.model.train(was_training)
        a, g = store["a"].detach(), store["g"].detach()
        if self.layout == "nhwc":
            a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), idx
