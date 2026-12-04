"""Tests for repository inspection and upload validation (no torch required)."""
import io

import pytest
from PIL import Image

from src.utils import readiness
from src.utils.uploads import UploadError, validate_image_bytes


def _png(w=64, h=48, mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, (w, h), 120).save(buf, "PNG")
    return buf.getvalue()


def test_pipelines_cover_all_domains():
    table = readiness.pipeline_table()
    assert set(readiness.DOMAINS) <= set(table)
    assert all(p["models"] for p in table.values())


def test_registered_models_match_source_files():
    reg = readiness.registered_models()
    assert {"efficientnet", "convnext", "swin", "vit", "beit"} <= set(reg)
    assert all(v["source_exists"] and v["timm_name"] for v in reg.values())


def test_missing_checkpoints_are_reported_not_assumed():
    rd = readiness.domain_readiness("oral")
    if not rd["ensemble_present"]:
        assert not rd["ready"] and rd["missing_files"]


def test_stages_and_status_shapes():
    stages = readiness.pipeline_stages()
    assert [s["name"] for s in stages][0] == "Image" and len(stages) == 7
    assert readiness.system_status().level in {"ready", "partial", "not_ready"}


def test_dataset_status_never_invents_results():
    for d in readiness.dataset_status():
        if not d["evaluation"]:
            assert readiness.load_metrics(readiness.ROOT, d["id"], "test") is None


def test_upload_accepts_valid_png():
    info = validate_image_bytes("scan.PNG", _png())
    assert (info.width, info.height) == (64, 48) and info.format == "PNG"


@pytest.mark.parametrize("name,data", [("a.gif", _png()), ("a.png", b""), ("a.png", b"not an image"), ("a.png", _png(8, 8))])
def test_upload_rejects_bad_input(name, data):
    with pytest.raises(UploadError):
        validate_image_bytes(name, data)


def test_upload_rejects_extension_content_mismatch():
    buf = io.BytesIO(); Image.new("RGB", (64, 64)).save(buf, "GIF")
    with pytest.raises(UploadError):
        validate_image_bytes("x.png", buf.getvalue())
