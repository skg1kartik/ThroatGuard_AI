"""Preprocessing: quality checks, corruption detection, CLAHE, stain normalisation, eval transforms."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ImageLike = Union[Image.Image, np.ndarray]


def to_rgb_array(image: ImageLike) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr[..., :3].astype(np.uint8)


# ----------------------------------------------------------------------------- quality
@dataclass
class QualityReport:
    ok: bool
    blur_score: float
    brightness: float
    contrast: float
    width: int
    height: int
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def check_image_quality(
    image: ImageLike,
    blur_threshold: float = 60.0,
    min_brightness: float = 35.0,
    max_brightness: float = 225.0,
    min_size: int = 64,
    min_contrast: float = 12.0,
) -> QualityReport:
    """Heuristic quality screen (blur via Laplacian variance, brightness, contrast, size).

    Thresholds are heuristics, NOT clinically validated; tune per dataset.
    """
    rgb = to_rgb_array(image)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = 256.0 / max(h, w)
    if scale < 1.0:  # make the blur score resolution-comparable
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())
    issues: List[str] = []
    if min(h, w) < min_size:
        issues.append(f"image too small ({w}x{h})")
    if blur < blur_threshold:
        issues.append(f"possibly blurred (Laplacian variance {blur:.1f} < {blur_threshold})")
    if brightness < min_brightness:
        issues.append(f"too dark (mean {brightness:.1f})")
    if brightness > max_brightness:
        issues.append(f"too bright (mean {brightness:.1f})")
    if contrast < min_contrast:
        issues.append(f"low contrast (std {contrast:.1f})")
    return QualityReport(not issues, blur, brightness, contrast, w, h, issues)


def is_corrupted(path: str | Path) -> Tuple[bool, Optional[str]]:
    """Return (corrupted, error). Opens twice because PIL.verify() invalidates the handle."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
        return False, None
    except Exception as e:  # noqa: BLE001
        return True, f"{type(e).__name__}: {e}"


# ----------------------------------------------------------------------------- CLAHE / stain
def apply_clahe(rgb: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


class ReinhardStainNormalizer:
    """Reinhard colour normalisation in LAB space.

    Target statistics are FITTED from reference (training) images - no magic constants are baked in.
    """

    def __init__(self, target_mean: Optional[Sequence[float]] = None, target_std: Optional[Sequence[float]] = None):
        self.target_mean = None if target_mean is None else np.asarray(target_mean, dtype=np.float64)
        self.target_std = None if target_std is None else np.asarray(target_std, dtype=np.float64)

    @staticmethod
    def _stats(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
        return lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6

    def fit(self, images: Sequence[ImageLike]) -> "ReinhardStainNormalizer":
        stats = [self._stats(to_rgb_array(im)) for im in images]
        self.target_mean = np.mean([s[0] for s in stats], axis=0)
        self.target_std = np.mean([s[1] for s in stats], axis=0)
        return self

    def to_dict(self) -> Dict[str, List[float]]:
        return {"mean": self.target_mean.tolist(), "std": self.target_std.tolist()}

    def __call__(self, image: ImageLike) -> np.ndarray:
        if self.target_mean is None:
            raise RuntimeError("ReinhardStainNormalizer must be fitted (or given target stats) first.")
        rgb = to_rgb_array(image)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
        m, s = self._stats(rgb)
        lab = (lab - m) / s * self.target_std + self.target_mean
        lab = np.clip(lab, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


class _Prep:
    """Deterministic PIL->PIL preprocessing (stain normalisation, CLAHE)."""

    def __init__(self, clahe: bool = False, stain: Optional[ReinhardStainNormalizer] = None):
        self.clahe, self.stain = clahe, stain

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.stain is None and not self.clahe:
            return img
        arr = to_rgb_array(img)
        if self.stain is not None:
            arr = self.stain(arr)
        if self.clahe:
            arr = apply_clahe(arr)
        return Image.fromarray(arr)


def make_preprocessing_spec(
    image_size: int = 224,
    clahe: bool = False,
    stain_target: Optional[Dict[str, List[float]]] = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> Dict[str, Any]:
    """Serialisable spec stored in checkpoints so inference reproduces training preprocessing."""
    return {"image_size": image_size, "clahe": clahe, "stain_target": stain_target, "mean": list(mean), "std": list(std)}


def build_prep(spec: Dict[str, Any]) -> _Prep:
    stain = None
    if spec.get("stain_target"):
        stain = ReinhardStainNormalizer(spec["stain_target"]["mean"], spec["stain_target"]["std"])
    return _Prep(spec.get("clahe", False), stain)


def build_eval_transform(spec: Dict[str, Any]):
    """Deterministic evaluation/inference transform: prep -> resize -> tensor -> normalise."""
    from torchvision import transforms as T

    size = int(spec["image_size"])
    return T.Compose([
        build_prep(spec),
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(spec["mean"], spec["std"]),
    ])
