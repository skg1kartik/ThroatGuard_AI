from .base import BackboneClassifier


class EfficientNetV2S(BackboneClassifier):
    FAMILY = "efficientnet"
    DEFAULT_TIMM_NAME = "tf_efficientnetv2_s"
