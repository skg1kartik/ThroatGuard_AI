from .base import BackboneClassifier


class ViTBase16(BackboneClassifier):
    FAMILY = "vit"
    DEFAULT_TIMM_NAME = "vit_base_patch16_224"
