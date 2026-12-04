"""Training augmentation tuned for medical images.

Design rules (clinical plausibility):
* Oral / laryngeal endoscopic images have a canonical orientation -> NO vertical flips, only small rotations.
* Histopathology patches are rotation/flip invariant -> flips + 90-degree rotations are allowed.
* Colour jitter is deliberately mild; hue shifts are tiny because colour carries diagnostic information.
* No cut-and-paste / heavy elastic / mixup style operations that could destroy lesion structure.
"""
from __future__ import annotations

import random
from typing import Any, Dict, Optional

import torch
from torchvision import transforms as T

from .preprocessing import build_prep


class AddGaussianNoise:
    def __init__(self, std: float = 0.02, p: float = 0.3):
        self.std, self.p = std, p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.std <= 0 or random.random() > self.p:
            return x
        return (x + torch.randn_like(x) * self.std).clamp(0.0, 1.0)


class RandomRotate90:
    def __call__(self, img):
        k = random.randint(0, 3)
        return img.rotate(90 * k) if k else img


def build_train_transform(spec: Dict[str, Any], domain: Optional[str] = None, aug: Optional[Dict[str, Any]] = None):
    """Build the training transform. `spec` is a preprocessing spec (see preprocessing.make_preprocessing_spec)."""
    aug = aug or {}
    size = int(spec["image_size"])
    histo = domain == "histopathology"
    ops = [build_prep(spec)]
    ops.append(T.RandomResizedCrop(size, scale=tuple(aug.get("scale", (0.75, 1.0))), ratio=(0.9, 1.1),
                                   interpolation=T.InterpolationMode.BICUBIC))
    ops.append(T.RandomHorizontalFlip(0.5))
    if histo:
        ops.append(T.RandomVerticalFlip(0.5))
        ops.append(RandomRotate90())
    else:
        deg = float(aug.get("rotation_degrees", 15))
        if deg > 0:
            ops.append(T.RandomRotation(deg))
    tr = float(aug.get("affine_translate", 0.05))
    ops.append(T.RandomApply([T.RandomAffine(degrees=0, translate=(tr, tr), scale=(0.95, 1.05))], p=0.5))
    cj = aug.get("color_jitter", {"brightness": 0.2, "contrast": 0.2, "saturation": 0.1, "hue": 0.02})
    if cj:
        ops.append(T.ColorJitter(**cj))
    ops.append(T.ToTensor())
    ops.append(AddGaussianNoise(float(aug.get("gaussian_noise_std", 0.02)), float(aug.get("gaussian_noise_p", 0.3))))
    ops.append(T.Normalize(spec["mean"], spec["std"]))
    return T.Compose(ops)
