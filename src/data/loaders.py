"""Torch datasets / dataloaders built from manifests and splits."""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .augmentation import build_train_transform
from .datasets import build_and_save_manifest, default_manifest_path
from .preprocessing import ReinhardStainNormalizer, build_eval_transform, make_preprocessing_spec
from .splits import load_splits, make_group_splits, save_splits, splits_exist


class ManifestDataset(Dataset):
    """Returns (image_tensor, {task: label_index}); label_index = -1 where the label is missing."""

    def __init__(self, df: pd.DataFrame, task_classes: Dict[str, List[str]], transform=None):
        self.df = df.reset_index(drop=True)
        self.task_classes = task_classes
        self.transform = transform
        self.maps = {t: {c: i for i, c in enumerate(cl)} for t, cl in task_classes.items()}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        targets = {}
        for t, m in self.maps.items():
            v = row.get(t)
            targets[t] = torch.tensor(m.get(str(v), -1) if not pd.isna(v) else -1, dtype=torch.long)
        return img, targets


@dataclass
class DataBundle:
    loaders: Dict[str, DataLoader]
    dfs: Dict[str, pd.DataFrame]
    task_classes: Dict[str, List[str]]
    primary_task: str
    class_weights: Optional[torch.Tensor]
    preprocessing: Dict[str, Any]
    split_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def class_names(self) -> List[str]:
        return self.task_classes[self.primary_task]


def derive_classes(series: pd.Series, class_order: Optional[List[str]] = None) -> List[str]:
    present = sorted({str(v) for v in series.dropna().unique()})
    if class_order:
        ordered = [c for c in class_order if c in present]
        extra = [c for c in present if c not in ordered]
        if extra:
            warnings.warn(f"Labels {extra} not in class_order - appended at the end")
        return ordered + extra
    return present


def get_eval_loader(df: pd.DataFrame, task_classes, spec, batch_size=32, num_workers=0) -> DataLoader:
    ds = ManifestDataset(df, task_classes, build_eval_transform(spec))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def prepare_manifest_and_splits(cfg: Dict[str, Any]):
    """Create (if missing) the manifest and patient-level splits; returns (splits, info)."""
    data = cfg["data"]
    data["manifest"] = str(default_manifest_path(data))
    if not Path(data["manifest"]).exists():
        build_and_save_manifest(data, drop_corrupted=cfg.get("preprocessing", {}).get("drop_corrupted", True))
    splits_dir = data.get("splits_dir", "data/splits")
    if not splits_exist(splits_dir):
        df = pd.read_csv(data["manifest"], dtype={"patient_id": str}, keep_default_na=False, na_values=[""])
        label_col = data.get("label_column", "label")
        splits, info = make_group_splits(df, data.get("split_ratios", (0.7, 0.15, 0.15)), cfg.get("seed", 42), label_col)
        save_splits(splits, info, splits_dir)
    info_path = Path(splits_dir) / "split_info.json"
    info = json.load(open(info_path)) if info_path.exists() else {}
    return load_splits(splits_dir), info


def build_data_bundle(cfg: Dict[str, Any], multitask: Optional[bool] = None, for_training: bool = True) -> DataBundle:
    data, tr = cfg["data"], cfg.get("training", {})
    multitask = tr.get("multitask", False) if multitask is None else multitask
    splits, info = prepare_manifest_and_splits(cfg)
    primary = data.get("label_column", "label")
    tasks = list(data.get("tasks") or [primary]) if multitask else [primary]
    if primary not in tasks:
        tasks = [primary] + tasks
    all_df = pd.concat(splits.values(), ignore_index=True)
    task_classes: Dict[str, List[str]] = {}
    for t in tasks:
        if t not in all_df.columns:
            raise KeyError(f"Task/label column '{t}' missing from manifest columns {list(all_df.columns)}")
        order = data.get("class_order") if t == primary else None
        classes = derive_classes(all_df[t], order)
        if classes:
            task_classes[t] = classes
        else:
            warnings.warn(f"Task {t}: no labels available - head disabled")
    if primary not in task_classes:
        raise ValueError(f"Primary task '{primary}' has no labels")
    # drop rows with no primary label in single-task mode (never fabricate)
    if not multitask:
        splits = {k: v[v[primary].notna()].reset_index(drop=True) for k, v in splits.items()}
    cm_dir = Path("data/metadata")
    cm_dir.mkdir(parents=True, exist_ok=True)
    with open(cm_dir / f"{data['dataset']}_classes.json", "w") as f:
        json.dump(task_classes, f, indent=2)

    size = int(cfg.get("model", {}).get("image_size", data.get("image_size", 224)))
    pre = cfg.get("preprocessing", {})
    stain_target = None
    if pre.get("stain_norm", "none") == "reinhard":
        sample = splits["train"]["path"].sample(min(int(pre.get("stain_sample_size", 50)), len(splits["train"])), random_state=cfg.get("seed", 42))
        stain_target = ReinhardStainNormalizer().fit([Image.open(p).convert("RGB") for p in sample]).to_dict()
    spec = make_preprocessing_spec(size, bool(pre.get("clahe", False)), stain_target)

    bs, nw = int(tr.get("batch_size", 32)), int(data.get("num_workers", 0))
    train_tf = build_train_transform(spec, data.get("domain"), cfg.get("augmentation")) if cfg.get("augmentation", {}).get("enabled", True) \
        else build_eval_transform(spec)
    eval_tf = build_eval_transform(spec)
    loaders = {
        "train": DataLoader(ManifestDataset(splits["train"], task_classes, train_tf), batch_size=bs, shuffle=True, num_workers=nw, drop_last=len(splits["train"]) > bs),
        "val": DataLoader(ManifestDataset(splits["val"], task_classes, eval_tf), batch_size=bs, shuffle=False, num_workers=nw),
        "test": DataLoader(ManifestDataset(splits["test"], task_classes, eval_tf), batch_size=bs, shuffle=False, num_workers=nw),
    }
    # class weights from TRAIN only
    from ..training.losses import compute_class_weights
    cmap = {c: i for i, c in enumerate(task_classes[primary])}
    ytrain = np.array([cmap[str(v)] for v in splits["train"][primary].dropna()])
    cw = compute_class_weights(ytrain, len(task_classes[primary]), split="train")
    return DataBundle(loaders, splits, task_classes, primary, cw, spec, info)
