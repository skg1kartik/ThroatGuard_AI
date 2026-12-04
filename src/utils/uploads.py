"""Validation of user-supplied images before they reach the inference pipeline.

Checks extension, size, decodability, real image format (not just the file name) and pixel count, and builds a
bounded-size RGB preview so very large images never overload the browser. Pure PIL/NumPy: no torch required.
Nothing is written to disk and no pixel data is logged.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import List

import numpy as np
from PIL import Image

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "TIFF"}          # what PIL reports for the extensions above
MAX_BYTES = 50 * 1024 * 1024                              # 50 MB
MAX_PIXELS = 80_000_000                                   # ~80 megapixels
MIN_SIDE = 16
PREVIEW_MAX_SIDE = 1400


class UploadError(ValueError):
    """Raised with a user-readable message when an upload cannot be accepted."""


@dataclass
class UploadInfo:
    name: str
    size_bytes: int
    width: int
    height: int
    mode: str
    format: str
    preview: Image.Image
    warnings: List[str] = field(default_factory=list)

    @property
    def megapixels(self) -> float:
        return self.width * self.height / 1e6

    @property
    def size_label(self) -> str:
        b = self.size_bytes
        return f"{b / 1024:.0f} KB" if b < 1024 * 1024 else f"{b / 1024 / 1024:.1f} MB"


def _to_preview_rgb(im: Image.Image, warnings: List[str]) -> Image.Image:
    """RGB copy for display. 16-bit / float images are rescaled for the preview only (and flagged)."""
    if im.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.asarray(im, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        warnings.append("High bit-depth image: the preview is rescaled for display. The pipeline converts images to 8-bit RGB "
                        "without rescaling, so its input may look different from this preview.")
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    if im.mode in ("RGBA", "LA", "P"):
        warnings.append("The image has transparency or a palette; it is flattened to RGB for analysis.")
    return im.convert("RGB")


def validate_image_bytes(name: str, data: bytes) -> UploadInfo:
    """Validate an uploaded file. Returns UploadInfo or raises UploadError with an actionable message."""
    ext = PurePath(name or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadError(f"'{ext or 'no extension'}' is not a supported format. Use JPG, JPEG, PNG, BMP or TIFF.")
    if not data:
        raise UploadError("The file is empty. Choose a different image.")
    if len(data) > MAX_BYTES:
        raise UploadError(f"The file is {len(data) / 1024 / 1024:.1f} MB; the limit is {MAX_BYTES // 1024 // 1024} MB. "
                          "Export a smaller copy of the image.")
    try:
        with Image.open(io.BytesIO(data)) as probe:            # header only: cheap, enforces the pixel limit before decoding
            fmt, (w, h), mode = probe.format or "", probe.size, probe.mode
            if fmt not in ALLOWED_FORMATS:
                raise UploadError(f"The file content is {fmt or 'not a recognised image'}, which does not match a supported "
                                  "format (JPEG, PNG, BMP, TIFF).")
            if min(w, h) < MIN_SIDE:
                raise UploadError(f"The image is {w} x {h} px, which is too small to analyse.")
            if w * h > MAX_PIXELS:
                raise UploadError(f"The image is {w * h / 1e6:.0f} megapixels; the limit is {MAX_PIXELS // 1_000_000} MP. "
                                  "Downsample or crop it first.")
            probe.verify()
        warnings: List[str] = []
        with Image.open(io.BytesIO(data)) as im:               # verify() invalidates the handle, so reopen to decode
            im.load()
            if getattr(im, "n_frames", 1) > 1:
                warnings.append(f"The file has {im.n_frames} frames/pages; only the first is analysed.")
            preview = _to_preview_rgb(im, warnings)
    except UploadError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadError("The image is too large to open safely.") from exc
    except Exception as exc:  # noqa: BLE001 - any decode failure becomes a readable message
        raise UploadError("The file could not be read as an image. It may be corrupted or truncated; try re-exporting it.") from exc
    preview.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE), Image.LANCZOS)
    return UploadInfo(name=PurePath(name).name, size_bytes=len(data), width=w, height=h, mode=mode, format=fmt,
                      preview=preview, warnings=warnings)
