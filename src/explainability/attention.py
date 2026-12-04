"""Attention rollout for ViT / BEiT (class-agnostic).

Applicable only to architectures with global token attention and a patch grid (ViT, BEiT). Swin uses windowed
attention, so Grad-CAM on its last stage is used instead. Attention maps are NOT causal explanations - treat them
as visual hints only.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class AttentionRollout:
    def __init__(self, model):
        self.model = model

    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None) -> Tuple[np.ndarray, int]:
        mods = self.model.attention_modules()
        captured, handles, old_fused = [], [], []
        for m in mods:
            old_fused.append(getattr(m, "fused_attn", None))
            if hasattr(m, "fused_attn"):
                m.fused_attn = False          # force explicit attention matrix computation
            handles.append(m.attn_drop.register_forward_hook(lambda _m, inp, _o: captured.append(inp[0].detach())))
        self.model.eval()
        try:
            with torch.no_grad():
                logits = self.model(x)
        finally:
            for h in handles:
                h.remove()
            for m, f in zip(mods, old_fused):
                if f is not None:
                    m.fused_attn = f
        if len(captured) != len(mods):
            raise RuntimeError("Could not capture attention maps (timm version incompatibility?).")
        idx = int(logits[0].argmax()) if class_idx is None else int(class_idx)
        n_tok = captured[0].shape[-1]
        rollout = torch.eye(n_tok)
        for a in captured:
            a = a[0].mean(0).cpu()                       # mean over heads (N, N)
            a = a + torch.eye(n_tok)
            a = a / a.sum(-1, keepdim=True)
            rollout = a @ rollout
        n_prefix = getattr(self.model.backbone, "num_prefix_tokens", 1)
        vec = rollout[0, n_prefix:] if n_prefix > 0 else rollout.mean(0)
        gh, gw = self.model.backbone.patch_embed.grid_size
        cam = vec.reshape(1, 1, gh, gw)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.numpy(), idx
