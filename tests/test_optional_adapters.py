import numpy as np
import pytest
import torch

from src.data.datasets import OcelotAdapter
from src.models.external_weights import load_external_embeddings, load_external_weights
from src.models.model_factory import build_model


def test_ocelot_is_not_a_classification_dataset(tmp_path):
    (tmp_path / "cell").mkdir()
    from PIL import Image
    Image.fromarray(np.zeros((70, 70, 3), np.uint8)).save(tmp_path / "cell" / "a.png")
    ad = OcelotAdapter({"dataset": "ocelot", "root": str(tmp_path)})
    df = ad.build_manifest()
    assert df["label"].isna().all() and df["kind"].tolist() == ["cell"]
    with pytest.raises(NotImplementedError):
        ad.refuse_classification()


def test_external_weights_compatibility_check(tmp_path):
    src = build_model("convnext", 3, pretrained=False, timm_name="convnext_atto")
    p = tmp_path / "w.pt"
    torch.save({"state_dict": src.state_dict()}, p)
    dst = build_model("convnext", 5, pretrained=False, timm_name="convnext_atto")
    info = load_external_weights(dst, p)
    assert info["fraction"] > 0.99
    other = build_model("efficientnet", 3, pretrained=False, timm_name="efficientnet_b0")
    with pytest.raises(ValueError):
        load_external_weights(other, p)                 # incompatible architecture is refused
    with pytest.raises(FileNotFoundError):
        load_external_weights(dst, tmp_path / "missing.pt")
    np.save(tmp_path / "e.npy", np.ones((2, 4)))
    assert load_external_embeddings(tmp_path / "e.npy").shape == (2, 4)
