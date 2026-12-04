import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from check_data_leakage import find_leakage, has_failure
from src.data.splits import make_group_splits, save_splits

ROOT = Path(__file__).resolve().parents[1]


def _df(n_patients=40, per=3):
    rows = [{"path": f"p{p}_{k}.png", "patient_id": f"P{p}", "label": "a" if p % 2 else "b"} for p in range(n_patients) for k in range(per)]
    return pd.DataFrame(rows)


def test_no_patient_overlap_and_ratios():
    splits, info = make_group_splits(_df(100), seed=1)
    ids = {k: set(v["patient_id"]) for k, v in splits.items()}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
    assert info["patient_level"] and sum(info["n_images"].values()) == 300
    assert 0.6 < info["n_images"]["train"] / 300 < 0.8
    assert not has_failure(find_leakage(splits))


def test_seed_reproducible_and_changes():
    a, _ = make_group_splits(_df(), seed=3)
    b, _ = make_group_splits(_df(), seed=3)
    c, _ = make_group_splits(_df(), seed=4)
    assert a["test"]["patient_id"].tolist() == b["test"]["patient_id"].tolist()
    assert a["test"]["patient_id"].tolist() != c["test"]["patient_id"].tolist()


def test_leakage_detected():
    splits, _ = make_group_splits(_df(), seed=0)
    splits["test"] = pd.concat([splits["test"], splits["train"].iloc[:1].assign(path="other.png")])
    res = find_leakage(splits)
    assert res["patient_overlap"] and has_failure(res)


def test_missing_ids_warn_and_strict():
    df = _df().assign(patient_id="")
    with pytest.warns(UserWarning):
        splits, info = make_group_splits(df, seed=0)
    assert not info["patient_level"]
    assert has_failure(find_leakage(splits), strict=True) and not has_failure(find_leakage(splits), strict=False)


def test_script_exit_codes(tmp_path):
    splits, info = make_group_splits(_df(), seed=0)
    good = tmp_path / "good"
    save_splits(splits, info, good)
    run = lambda d: subprocess.run([sys.executable, str(ROOT / "scripts" / "check_data_leakage.py"), "--splits-dir", str(d)], capture_output=True, text=True)
    assert run(good).returncode == 0
    splits["val"] = pd.concat([splits["val"], splits["train"].iloc[:1].assign(path="x.png")])
    bad = tmp_path / "bad"
    save_splits(splits, info, bad)
    r = run(bad)
    assert r.returncode == 1 and "LEAK" in r.stdout
