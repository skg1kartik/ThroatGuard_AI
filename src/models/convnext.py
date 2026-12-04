from .base import BackboneClassifier


class ConvNeXtTiny(BackboneClassifier):
    FAMILY = "convnext"
    DEFAULT_TIMM_NAME = "convnext_tiny"
