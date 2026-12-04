import pytest
import torch

from src.models.model_factory import REGISTRY, build_model, canonical_name
from src.explainability.visualize import explain


@pytest.mark.parametrize("name", list(REGISTRY))
def test_forward_pass_and_features(name):
    m = build_model(name, 4, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits, feats = m(x), m.forward_features(x)
    assert logits.shape == (2, 4) and feats.shape == (2, m.feature_dim)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("name", list(REGISTRY))
def test_explainability_all_models(name):
    m = build_model(name, 3, pretrained=False).eval()
    cam, idx, method = explain(m, torch.randn(1, 3, 224, 224))
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1.0 + 1e-6 and 0 <= idx < 3
    assert method == ("attention_rollout" if name in {"vit", "beit"} else "grad_cam")


def test_factory_aliases_and_errors():
    assert canonical_name("ConvNeXt_Tiny") == "convnext" and canonical_name("efficientnetv2") == "efficientnet"
    with pytest.raises(KeyError):
        canonical_name("resnet")


def test_multitask_heads():
    tc = {"TD": ["WD", "MD", "PD"], "LNM": ["neg", "pos"]}
    m = build_model("convnext", 3, pretrained=False, timm_name="convnext_atto", task_classes=tc, primary_task="TD").eval()
    x = torch.randn(2, 3, 64, 64)
    out = m.forward_all(x)
    assert out["TD"].shape == (2, 3) and out["LNM"].shape == (2, 2) and m(x).shape == (2, 3)
