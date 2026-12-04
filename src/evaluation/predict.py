"""Collect logits/embeddings from models over a dataloader."""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch


@torch.no_grad()
def collect_outputs(model, loader, device, task: str, want_features: bool = False):
    """Returns dict(logits, labels, features|None, ms_per_image). Samples with missing label (-1) are skipped."""
    model.eval().to(device)
    L, Y, Fs, t_total, n = [], [], [], 0.0, 0
    for x, tg in loader:
        x = x.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits, feats = model.forward_with_features(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_total += time.perf_counter() - t0
        n += x.size(0)
        y = tg[task]
        m = (y >= 0).cpu().numpy()
        L.append(logits.float().cpu().numpy()[m])
        Y.append(y.numpy()[m])
        if want_features:
            Fs.append(feats.float().cpu().numpy()[m])
    return {"logits": np.concatenate(L), "labels": np.concatenate(Y),
            "features": np.concatenate(Fs) if want_features else None, "ms_per_image": 1000 * t_total / max(n, 1)}
