from .base import BackboneClassifier


class SwinTiny(BackboneClassifier):
    FAMILY = "swin"
    DEFAULT_TIMM_NAME = "swin_tiny_patch4_window7_224"
