"""Dispatch to the right explainer and save original / heatmap / overlay figures."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .attention import AttentionRollout
from .gradcam import GradCAM


def explain(model, x: torch.Tensor, class_idx: Optional[int] = None) -> Tuple[np.ndarray, int, str]:
    """x: (1,3,H,W) normalised tensor. Returns (heatmap in [0,1], class index, method)."""
    if model.explain_method == "attention":
        cam, idx = AttentionRollout(model)(x, class_idx)
        return cam, idx, "attention_rollout"
    cam, idx = GradCAM(model, model.gradcam_target_layer(), model.activation_layout)(x, class_idx)
    return cam, idx, "grad_cam"


def overlay_heatmap(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (alpha * heat + (1 - alpha) * rgb).clip(0, 255).astype(np.uint8)


def save_explanation_figure(rgb: np.ndarray, cam: np.ndarray, path: str | Path, title: str = "") -> str:
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
    ax[0].imshow(rgb); ax[0].set_title("original")
    ax[1].imshow(cam, cmap="jet", vmin=0, vmax=1); ax[1].set_title("heatmap")
    ax[2].imshow(overlay_heatmap(rgb, cam)); ax[2].set_title("overlay")
    for a in ax:
        a.axis("off")
    fig.suptitle((title + " - " if title else "") + "experimental visualisation, not a diagnosis", fontsize=9)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)
