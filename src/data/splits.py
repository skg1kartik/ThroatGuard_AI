"""Patient-level (group-aware) train/val/test splitting. Prevents patient leakage by construction."""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SPLIT_NAMES = ("train", "val", "test")


def has_patient_ids(df: pd.DataFrame, col: str = "patient_id") -> bool:
    if col not in df.columns:
        return False
    s = df[col].fillna("").astype(str).str.strip()
    return bool((s != "").all())


def _group_series(df: pd.DataFrame, col: str) -> Tuple[pd.Series, bool]:
    """Group key per row. Rows without patient id become singleton groups (flagged as image-level)."""
    if col in df.columns:
        s = df[col].fillna("").astype(str).str.strip()
    else:
        s = pd.Series([""] * len(df), index=df.index)
    patient_level = bool((s != "").all())
    if not patient_level:
        warnings.warn("Patient IDs missing for some/all images: those images are split individually. "
                      "Patient-level leakage CANNOT be excluded - supply patient ids (data.patient_id_regex / CSV column).")
    keys = [v if v else f"__img_{i}" for i, v in zip(df.index, s)]
    return pd.Series(keys, index=df.index), patient_level


def make_group_splits(
    df: pd.DataFrame,
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    label_col: str = "label",
    group_col: str = "patient_id",
) -> Tuple[Dict[str, pd.DataFrame], Dict]:
    """Split by patient. Groups are stratified by their majority label; seed-controlled."""
    if abs(sum(ratios) - 1.0) > 1e-6 or len(ratios) != 3:
        raise ValueError("ratios must be 3 numbers summing to 1")
    df = df.reset_index(drop=True)
    groups, patient_level = _group_series(df, group_col)
    lab = df[label_col].fillna("__none__").astype(str) if label_col in df else pd.Series(["__none__"] * len(df))
    g = pd.DataFrame({"group": groups, "label": lab})
    major = g.groupby("group")["label"].agg(lambda s: s.value_counts().index[0])
    rng = np.random.RandomState(seed)
    assign: Dict[str, str] = {}
    for _, grp_ids in major.groupby(major):
        ids = sorted(grp_ids.index.tolist())
        rng.shuffle(ids)
        n = len(ids)
        n_val, n_test = int(round(n * ratios[1])), int(round(n * ratios[2]))
        if n >= 3:
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        elif n == 2:
            n_val, n_test = 0, 1
        else:
            n_val, n_test = 0, 0
        n_train = n - n_val - n_test
        for i, gid in enumerate(ids):
            assign[gid] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    df["_split"] = groups.map(assign)
    splits = {s: df[df["_split"] == s].drop(columns="_split").reset_index(drop=True) for s in SPLIT_NAMES}
    for s, d in splits.items():
        if len(d) == 0:
            raise ValueError(f"Split '{s}' is empty - dataset too small for ratios {ratios}.")
    info = {
        "seed": seed, "ratios": list(ratios), "patient_level": patient_level,
        "n_images": {s: int(len(d)) for s, d in splits.items()},
        "n_groups": {s: int(groups[df["_split"] == s].nunique()) for s in SPLIT_NAMES},
    }
    return splits, info


def save_splits(splits: Dict[str, pd.DataFrame], info: Dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_csv(out / f"{name}.csv", index=False)
    with open(out / "split_info.json", "w") as f:
        json.dump(info, f, indent=2)


def load_splits(split_dir: str | Path) -> Dict[str, pd.DataFrame]:
    d = Path(split_dir)
    return {s: pd.read_csv(d / f"{s}.csv", dtype={"patient_id": str}, keep_default_na=False, na_values=[""]) for s in SPLIT_NAMES}


def splits_exist(split_dir: str | Path) -> bool:
    return all((Path(split_dir) / f"{s}.csv").exists() for s in SPLIT_NAMES)


def group_holdout(groups: Optional[Sequence], frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Index split (train_idx, holdout_idx) that keeps each group intact (random if groups is None)."""
    n = len(groups) if groups is not None else None
    rng = np.random.RandomState(seed)
    if groups is None:
        raise ValueError("pass `groups` (use range(n) for sample-level)")
    groups = np.asarray([
        (str(x).strip() if x is not None and not pd.isna(x) else "") or f"__{i}"
        for i, x in enumerate(groups)
    ])
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    k = max(1, int(round(len(uniq) * frac)))
    hold = set(uniq[:k])
    mask = np.array([g in hold for g in groups])
    return np.where(~mask)[0], np.where(mask)[0]
