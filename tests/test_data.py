import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.datasets import FolderAdapter, CsvAdapter, parse_label, parse_patient_id, is_missing
from src.data.loaders import build_data_bundle
from src.data.preprocessing import check_image_quality, is_corrupted, apply_clahe, ReinhardStainNormalizer
from src.data.augmentation import build_train_transform
from src.data.preprocessing import make_preprocessing_spec


def test_label_parsing():
    m = {"healthy": "healthy", "opmd": "OPMD", "oral cancer": "cancer"}
    assert parse_label("Oral_Cancer", m) == "cancer"
    assert parse_label("OPMD", m) == "OPMD"
    assert parse_label("", m) is None and parse_label("NaN", m) is None
    with pytest.raises(ValueError):
        parse_label("mystery", m)          # never guess an unmapped label
    assert is_missing(float("nan")) and not is_missing("WD")


def test_patient_id_regex():
    assert parse_patient_id("P012_img3.png", r"^(P\d+)_") == "P012"
    assert parse_patient_id("x.png", None) is None


def test_folder_adapter_and_dataset_loading(synth):
    root, cfg = synth
    df = FolderAdapter(cfg["data"]).build_manifest()
    assert set(df["label"]) == {"healthy", "cancer"} and df["patient_id"].str.startswith("P").all()
    bundle = build_data_bundle(cfg)
    x, t = next(iter(bundle.loaders["train"]))
    assert x.shape[1:] == (3, 64, 64) and t[bundle.primary_task].dtype.is_floating_point is False
    assert bundle.class_names == ["healthy", "cancer"]


def test_unmapped_folder_raises(synth):
    root, cfg = synth
    (root / "weird").mkdir()
    Image.fromarray(np.zeros((70, 70, 3), np.uint8)).save(root / "weird" / "a.png")
    with pytest.raises(ValueError):
        FolderAdapter(cfg["data"]).build_manifest()


def test_csv_adapter_keeps_missing_labels(tmp_path):
    Image.fromarray(np.zeros((70, 70, 3), np.uint8)).save(tmp_path / "a.png")
    Image.fromarray(np.zeros((70, 70, 3), np.uint8)).save(tmp_path / "b.png")
    pd.DataFrame({"img": ["a.png", "b.png"], "pid": ["1", "2"], "td": ["WD", ""], "ln": ["", "neg"]}).to_csv(tmp_path / "ann.csv", index=False)
    cfg = {"dataset": "t", "domain": "histopathology", "root": str(tmp_path),
           "csv": {"file": "ann.csv", "path_column": "img", "patient_column": "pid", "task_columns": {"TD": "td", "LNM": "ln"}}}
    df = CsvAdapter(cfg).build_manifest()
    assert df["TD"].isna().tolist() == [False, True] and df["LNM"].isna().tolist() == [True, False]


def test_quality_and_corruption(tmp_path):
    sharp = (np.random.RandomState(0).rand(128, 128, 3) * 255).astype(np.uint8)
    assert check_image_quality(sharp).ok
    flat = np.full((128, 128, 3), 128, np.uint8)
    q = check_image_quality(flat)
    assert not q.ok and any("blur" in i for i in q.issues)
    assert any("dark" in i for i in check_image_quality(np.zeros((128, 128, 3), np.uint8)).issues)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert is_corrupted(bad)[0] and not is_corrupted_ok(tmp_path)


def is_corrupted_ok(tmp_path):
    p = tmp_path / "good.png"
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(p)
    return is_corrupted(p)[0]


def test_clahe_stain_and_augmentation():
    img = (np.random.RandomState(1).rand(80, 80, 3) * 255).astype(np.uint8)
    assert apply_clahe(img).shape == img.shape
    norm = ReinhardStainNormalizer().fit([img])
    assert norm(img).shape == img.shape
    spec = make_preprocessing_spec(32)
    for dom in ("oral", "histopathology"):
        t = build_train_transform(spec, dom)
        assert t(Image.fromarray(img)).shape == (3, 32, 32)
