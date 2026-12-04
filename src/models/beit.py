from .base import BackboneClassifier


class BEiTBase16(BackboneClassifier):
    FAMILY = "beit"
    DEFAULT_TIMM_NAME = "beit_base_patch16_224"
