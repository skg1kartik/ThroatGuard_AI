"""Dataset adapters -> unified manifest DataFrame.

Manifest columns: path, patient_id, dataset, domain, label (+ one column per extra task for multi-task data).

IMPORTANT: adapters never invent labels. Folder names / CSV values that are not covered by the
configured `label_map` raise an error so that the user must decide, instead of silently guessing.
Dataset layouts differ between releases - ALWAYS inspect your download with
`python scripts/prepare_datasets.py inspect <root>` and adjust the config.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "-1", "unknown", "missing"}

DEFAULT_ORAL_LABEL_MAP = {
    "healthy": "healthy", "normal": "healthy", "benign": "benign",
    "opmd": "OPMD", "oral potentially malignant disorders": "OPMD",
    "oral cancer": "cancer", "cancer": "cancer",
}


# ----------------------------------------------------------------------------- label parsing
def _norm_key(s: Any) -> str:
    return re.sub(r"[\s_\-]+", " ", str(s).strip().lower())


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return _norm_key(value) in MISSING_TOKENS


def parse_label(raw: Any, label_map: Optional[Dict[str, str]] = None, strict: bool = True) -> Optional[str]:
    """Map a raw label to its canonical name. Missing -> None. Unmapped -> ValueError (strict)."""
    if is_missing(raw):
        return None
    if not label_map:
        return str(raw).strip()
    key = _norm_key(raw)
    norm_map = {_norm_key(k): v for k, v in label_map.items()}
    if key in norm_map:
        return norm_map[key]
    if strict:
        raise ValueError(f"Unmapped label {raw!r}. Add it to data.label_map (known: {sorted(norm_map)}).")
    return None


def parse_patient_id(text: str, regex: Optional[str]) -> Optional[str]:
    """Extract a patient id from a file name/path using a user-supplied regex (first group, else whole match)."""
    if not regex:
        return None
    m = re.search(regex, text)
    if not m:
        return None
    return m.group(1) if m.groups() else m.group(0)


# ----------------------------------------------------------------------------- adapters
class BaseAdapter:
    name = "base"
    domain: Optional[str] = None

    def __init__(self, data_cfg: Dict[str, Any]):
        self.cfg = data_cfg
        self.root = Path(data_cfg["root"]) if data_cfg.get("root") else None

    def _check_root(self) -> Path:
        if self.root is None or not self.root.exists():
            raise FileNotFoundError(
                f"Dataset root {self.root} not found. Download the dataset yourself (see "
                f"`python scripts/prepare_datasets.py info`) and set data.root in the config.")
        return self.root

    def build_manifest(self) -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def _finish(self, rows: List[Dict[str, Any]]) -> pd.DataFrame:
        if not rows:
            raise RuntimeError(f"{self.name}: no images found under {self.root}")
        df = pd.DataFrame(rows)
        df["dataset"] = self.cfg.get("dataset", self.name)
        df["domain"] = self.cfg.get("domain", self.domain)
        return df


class FolderAdapter(BaseAdapter):
    """Class label = name of the image's parent folder (ImageFolder-like, nested layouts allowed)."""
    name = "folder"

    def build_manifest(self) -> pd.DataFrame:
        root = self._check_root()
        label_map = self.cfg.get("label_map")
        exclude = {_norm_key(x) for x in self.cfg.get("exclude_dirs", [])}
        regex = self.cfg.get("patient_id_regex")
        rows, unmapped = [], set()
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() not in IMG_EXTS or not p.is_file():
                continue
            rel_parts = {_norm_key(x) for x in p.relative_to(root).parts[:-1]}
            if rel_parts & exclude:
                continue
            try:
                label = parse_label(p.parent.name, label_map, strict=True)
            except ValueError:
                unmapped.add(p.parent.name)
                continue
            if label is None:
                continue
            pid = parse_patient_id(p.name, regex) or parse_patient_id(str(p.relative_to(root)), regex)
            rows.append({"path": str(p), "patient_id": pid if pid is not None else "", "label": label})
        if unmapped:
            raise ValueError(f"Folders without a label mapping: {sorted(unmapped)}. Extend data.label_map or data.exclude_dirs.")
        return self._finish(rows)


class CsvAdapter(BaseAdapter):
    """Annotation-file driven adapter (e.g. Multi-OSCC). Missing task labels stay missing (NaN) - never filled in."""
    name = "csv"

    def build_manifest(self) -> pd.DataFrame:
        root = self._check_root()
        c = self.cfg.get("csv") or {}
        csv_path = root / c.get("file", "annotations.csv")
        if not csv_path.exists():
            raise FileNotFoundError(f"Annotation file {csv_path} not found. Set data.csv.file (inspect the dataset first).")
        raw = pd.read_csv(csv_path, dtype=str)
        path_col = c.get("path_column", "image_path")
        needed = [path_col] + list((c.get("task_columns") or {}).values())
        if c.get("patient_column"):
            needed.append(c["patient_column"])
        if c.get("label_column"):
            needed.append(c["label_column"])
        missing = [col for col in needed if col not in raw.columns]
        if missing:
            raise KeyError(f"Columns {missing} not in {csv_path.name}; available: {list(raw.columns)}")
        label_map = self.cfg.get("label_map")
        img_root = root / c.get("image_root", "")
        out = pd.DataFrame({"path": [str(img_root / str(p)) for p in raw[path_col]]})
        if c.get("patient_column"):
            out["patient_id"] = raw[c["patient_column"]].fillna("").astype(str).values
        else:
            out["patient_id"] = [parse_patient_id(Path(p).name, self.cfg.get("patient_id_regex")) or "" for p in raw[path_col]]
        if c.get("label_column"):
            out["label"] = [parse_label(v, label_map, strict=True) for v in raw[c["label_column"]]]
        for task, col in (c.get("task_columns") or {}).items():
            out[task] = [parse_label(v, (self.cfg.get("task_label_maps") or {}).get(task), strict=True) for v in raw[col]]
        out = out[out["path"].map(lambda p: Path(p).suffix.lower() in IMG_EXTS)].reset_index(drop=True)
        return self._finish(out.to_dict("records"))


class OcelotAdapter(BaseAdapter):
    """OCELOT (cell/tissue segmentation-detection). NOT a cancer classification dataset.

    Only lists images (kind = cell|tissue) and attaches annotation paths if found. Classification
    training on it is refused on purpose.
    """
    name = "ocelot"
    domain = "histopathology"

    def build_manifest(self) -> pd.DataFrame:
        root = self._check_root()
        rows = []
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() in IMG_EXTS and p.parent.name.lower() in {"cell", "tissue"}:
                rows.append({"path": str(p), "patient_id": "", "label": None, "kind": p.parent.name.lower()})
        return self._finish(rows)

    def refuse_classification(self):
        raise NotImplementedError("OCELOT provides cell/tissue annotations, not cancer-class labels; "
                                  "it is only an optional histopathology understanding module.")


class DomainManifestAdapter(BaseAdapter):
    """Builds a domain-classification manifest from the manifests of other datasets.

    Labels = domain of the SOURCE DATASET. Caveat: a model trained this way can learn dataset-specific
    acquisition cues instead of true anatomy; document that when reporting results.
    """
    name = "domain"

    def build_manifest(self) -> pd.DataFrame:
        meta_dir = Path(self.cfg.get("metadata_dir", "data/metadata"))
        frames = []
        for f in sorted(meta_dir.glob("*_manifest.csv")):
            if f.name.startswith("domain"):
                continue
            df = pd.read_csv(f, dtype=str).fillna("")
            if "domain" not in df or df["domain"].eq("").all():
                continue
            df = df[df["domain"] != ""]
            df["patient_id"] = [f"{df['dataset'].iloc[0]}:{p}" if p else "" for p in df["patient_id"]]
            df["label"] = df["domain"]
            frames.append(df[["path", "patient_id", "dataset", "domain", "label"]])
        if not frames:
            raise RuntimeError("No per-dataset manifests found. Build them first (scripts/prepare_datasets.py build).")
        return pd.concat(frames, ignore_index=True)


ADAPTERS = {"folder": FolderAdapter, "csv": CsvAdapter, "ocelot": OcelotAdapter, "domain": DomainManifestAdapter}


def get_adapter(data_cfg: Dict[str, Any]) -> BaseAdapter:
    kind = data_cfg.get("adapter")
    if kind is None:
        kind = "domain" if data_cfg.get("dataset") == "domain" else ("ocelot" if data_cfg.get("dataset") == "ocelot" else "folder")
    if kind not in ADAPTERS:
        raise KeyError(f"Unknown adapter {kind!r}; options: {sorted(ADAPTERS)}")
    return ADAPTERS[kind](data_cfg)


def default_manifest_path(data_cfg: Dict[str, Any]) -> Path:
    return Path(data_cfg.get("manifest") or f"data/metadata/{data_cfg['dataset']}_manifest.csv")


def build_and_save_manifest(data_cfg: Dict[str, Any], drop_corrupted: bool = True) -> pd.DataFrame:
    from .preprocessing import is_corrupted

    df = get_adapter(data_cfg).build_manifest()
    if drop_corrupted:
        bad = [i for i, p in enumerate(df["path"]) if is_corrupted(p)[0]]
        if bad:
            warnings.warn(f"Dropping {len(bad)} corrupted images from manifest")
            df = df.drop(index=bad).reset_index(drop=True)
    out = default_manifest_path(data_cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df
