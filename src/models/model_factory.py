"""Config-driven model factory + checkpoint (de)serialisation."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .base import BackboneClassifier
from .beit import BEiTBase16
from .convnext import ConvNeXtTiny
from .efficientnet import EfficientNetV2S
from .multitask import enable_multitask
from .swin import SwinTiny
from .vit import ViTBase16

REGISTRY = {"efficientnet": EfficientNetV2S, "convnext": ConvNeXtTiny, "swin": SwinTiny, "vit": ViTBase16, "beit": BEiTBase16}
ALIASES = {
    "efficientnetv2": "efficientnet", "efficientnetv2_s": "efficientnet", "efficientnet_v2_s": "efficientnet",
    "convnext_tiny": "convnext", "swin_tiny": "swin", "swin_transformer": "swin",
    "vit_base": "vit", "vit_base_patch16": "vit", "vit_b16": "vit",
}


def canonical_name(name: str) -> str:
    n = name.lower().strip()
    n = ALIASES.get(n, n)
    if n not in REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(REGISTRY)}")
    return n


def build_model(name: str, num_classes: int, pretrained: bool = True, image_size: int = 224,
                drop_rate: float = 0.0, timm_name: Optional[str] = None,
                task_classes: Optional[Dict[str, List[str]]] = None, primary_task: Optional[str] = None) -> BackboneClassifier:
    cls = REGISTRY[canonical_name(name)]
    model = cls(num_classes, pretrained=pretrained, drop_rate=drop_rate, image_size=image_size, timm_name=timm_name)
    if task_classes:
        enable_multitask(model, task_classes, primary_task or next(iter(task_classes)))
    return model


def build_model_from_config(cfg: Dict[str, Any], name: Optional[str] = None, num_classes: int = 2,
                            task_classes=None, primary_task=None, pretrained: Optional[bool] = None) -> BackboneClassifier:
    m = cfg.get("model", {})
    name = canonical_name(name or m["name"])
    return build_model(
        name, num_classes, pretrained=m.get("pretrained", True) if pretrained is None else pretrained,
        image_size=m.get("image_size", 224), drop_rate=m.get("drop_rate", 0.0),
        timm_name=(m.get("timm_names") or {}).get(name), task_classes=task_classes, primary_task=primary_task)


def save_checkpoint(path: str | Path, model: BackboneClassifier, model_name: str, class_names: List[str],
                    preprocessing: Dict[str, Any], extra: Optional[Dict[str, Any]] = None,
                    task_classes: Optional[Dict[str, List[str]]] = None, primary_task: Optional[str] = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(), "model_name": canonical_name(model_name), "timm_name": model.timm_name,
        "num_classes": len(class_names), "class_names": class_names, "image_size": model.image_size,
        "preprocessing": preprocessing, "task_classes": task_classes if model.heads is not None else None,
        "primary_task": primary_task if model.heads is not None else None, **(extra or {}),
    }, path)


def load_checkpoint_model(path: str | Path, device="cpu") -> Tuple[BackboneClassifier, Dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], ckpt["num_classes"], pretrained=False, image_size=ckpt["image_size"],
                        timm_name=ckpt.get("timm_name"), task_classes=ckpt.get("task_classes"), primary_task=ckpt.get("primary_task"))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt
