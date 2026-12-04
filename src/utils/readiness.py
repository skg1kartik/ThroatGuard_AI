"""Read-only inspection of the repository: what is configured, what is present on disk, what is runnable.

Everything here is derived from files that actually exist (configs, source files, checkpoints, manifests,
metric CSVs). Nothing is assumed, nothing is invented, and this module deliberately does NOT import torch or
timm, so a UI can report accurate status even when the ML dependencies are not installed.

RESEARCH PROTOTYPE - NOT A MEDICAL DEVICE.
"""
from __future__ import annotations

import importlib.util
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import load_config

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ("oral", "laryngeal", "histopathology")
SPLITS = ("train", "val", "test")
ML_PACKAGES = ("torch", "torchvision", "timm", "cv2", "sklearn")

# Editorial description of each backbone. Statuses (code / checkpoints / readiness) are NOT stored here:
# they are computed from the repository by the functions below.
MODEL_INFO: Dict[str, Dict[str, str]] = {
    "efficientnet": {"display": "EfficientNetV2-S", "family": "Convolutional network",
                     "role": "Compact CNN baseline: strong accuracy per parameter on small medical datasets.",
                     "summary": "Compound-scaled convolutional blocks with fused-MBConv stages, trained for efficiency."},
    "convnext": {"display": "ConvNeXt-Tiny", "family": "Convolutional network",
                 "role": "Modernised CNN used in every domain; also the default backbone for single-model training.",
                 "summary": "A ResNet-style network redesigned with transformer-era choices (large kernels, LayerNorm)."},
    "swin": {"display": "Swin Transformer (Tiny)", "family": "Hierarchical vision transformer",
             "role": "Local-window attention with cross-window context for textured tissue structure.",
             "summary": "Shifted-window self-attention builds a multi-scale feature hierarchy."},
    "vit": {"display": "ViT-B/16", "family": "Vision transformer",
            "role": "Global patch-attention model; attention rollout is used for its explanation maps.",
            "summary": "Splits the image into 16x16 patches and models all patch relations with self-attention."},
    "beit": {"display": "BEiT (Base/16)", "family": "Vision transformer",
             "role": "Masked-image-modelling pretrained transformer, used in the histopathology pipeline.",
             "summary": "A ViT pretrained by predicting discrete visual tokens of masked patches."},
}

DOMAIN_LABEL = {"oral": "Oral cavity", "laryngeal": "Laryngeal", "histopathology": "Histopathology"}

# Metric columns written by src/evaluation/runner.py (COLS) in display order.
METRIC_COLUMNS = ["Accuracy", "Balanced Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1",
                  "MCC", "ROC-AUC", "PR-AUC", "Brier Score", "ECE"]


# --------------------------------------------------------------------------- helpers
def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _has_files(path: Path) -> bool:
    """True if the directory exists and contains at least one real file (ignoring .gitkeep)."""
    if not path.is_dir():
        return False
    try:
        return any(p.is_file() and p.name != ".gitkeep" for p in path.rglob("*"))
    except OSError:
        return False


def _count_rows(csv_path: Path) -> Optional[int]:
    if not csv_path.is_file():
        return None
    try:
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            return max(sum(1 for _ in f) - 1, 0)
    except OSError:
        return None


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def dependency_report() -> Dict[str, bool]:
    """Which ML packages can be imported (checked without importing them)."""
    return {name: importlib.util.find_spec(name) is not None for name in ML_PACKAGES}


# --------------------------------------------------------------------------- configuration
def load_top_config(root: Path = ROOT, name: str = "configs/ensemble.yaml") -> Dict[str, Any]:
    return load_config(root / name)


def pipeline_table(root: Path = ROOT) -> Dict[str, Dict[str, Any]]:
    """domain -> {config, models, dataset, class_names, image_size, data_root} from the real YAML files."""
    top = load_top_config(root)
    out: Dict[str, Dict[str, Any]] = {}
    for dom, pl in (top.get("pipelines") or {}).items():
        cfg_path = root / pl["config"]
        info: Dict[str, Any] = {"domain": dom, "config": pl["config"], "models": list(pl.get("models", [])),
                                "config_exists": cfg_path.is_file(), "dataset": pl.get("dataset")}
        if cfg_path.is_file():
            cfg = load_config(cfg_path)
            data = cfg.get("data", {})
            info.update(dataset=info["dataset"] or data.get("dataset"), class_names=list(data.get("class_order") or []),
                        image_size=cfg.get("model", {}).get("image_size", data.get("image_size")),
                        data_root=data.get("root"), adapter=data.get("adapter"), tasks=data.get("tasks"),
                        label_column=data.get("label_column"))
        out[dom] = info
    return out


def registered_models(root: Path = ROOT) -> Dict[str, Dict[str, Any]]:
    """Models registered in src/models/model_factory.py, with the timm name parsed from each source file."""
    factory = _read(root / "src/models/model_factory.py")
    block = re.search(r"REGISTRY\s*=\s*\{(.*?)\}", factory, re.S)
    keys = re.findall(r'"(\w+)"\s*:\s*\w+', block.group(1)) if block else []
    out = {}
    for k in keys:
        src = root / "src/models" / f"{k}.py"
        txt = _read(src)
        timm_name = re.search(r'DEFAULT_TIMM_NAME\s*=\s*"([^"]+)"', txt)
        family = re.search(r'FAMILY\s*=\s*"([^"]+)"', txt)
        out[k] = {"source": _rel(src, root), "source_exists": src.is_file(),
                  "timm_name": timm_name.group(1) if timm_name else None, "family_tag": family.group(1) if family else None}
    return out


# --------------------------------------------------------------------------- checkpoints / readiness
def checkpoint_path(root: Path, dataset: str, model: str) -> Path:
    return root / "checkpoints" / dataset / model / "best.pt"


def ensemble_path(root: Path, dataset: str) -> Path:
    return root / "checkpoints" / dataset / "ensemble.pt"


def domain_readiness(domain: str, root: Path = ROOT) -> Dict[str, Any]:
    """Can real inference run for this domain? File-presence based; compatibility is verified when loading."""
    table = pipeline_table(root)
    pl = table.get(domain)
    deps = dependency_report()
    missing_deps = [n for n in ("torch", "timm", "cv2") if not deps.get(n)]
    if pl is None or not pl.get("config_exists"):
        return {"domain": domain, "ready": False, "configured": False, "reason": "config_missing", "models": [],
                "missing_files": [], "missing_dependencies": missing_deps, "dataset": (pl or {}).get("dataset")}
    ds = pl["dataset"]
    ens = ensemble_path(root, ds)
    members, missing = [], []
    for m in pl["models"]:
        ck = checkpoint_path(root, ds, m)
        members.append({"model": m, "checkpoint": _rel(ck, root), "present": ck.is_file()})
        if not ck.is_file():
            missing.append(_rel(ck, root))
    if not ens.is_file():
        missing.append(_rel(ens, root))
    ready = not missing and not missing_deps
    reason = "ready" if ready else ("dependencies_missing" if missing_deps and not missing else "checkpoints_missing")
    return {"domain": domain, "ready": ready, "configured": True, "reason": reason, "dataset": ds,
            "config": pl["config"], "models": members, "ensemble_artifact": _rel(ens, root), "ensemble_present": ens.is_file(),
            "missing_files": missing, "missing_dependencies": missing_deps, "class_names": pl.get("class_names", []),
            "image_size": pl.get("image_size")}


def model_status(model: str, root: Path = ROOT) -> Dict[str, Any]:
    """Per-model status across every domain pipeline that lists it."""
    reg = registered_models(root)
    info = reg.get(model)
    table = pipeline_table(root)
    per_domain = []
    for dom, pl in table.items():
        if model not in pl["models"]:
            continue
        ds = pl.get("dataset")
        ck = checkpoint_path(root, ds, model) if ds else None
        ens = ensemble_path(root, ds) if ds else None
        ck_ok, ens_ok = bool(ck and ck.is_file()), bool(ens and ens.is_file())
        if info is None or not info["source_exists"]:
            state = "Not implemented"
        elif ck_ok and ens_ok and domain_readiness(dom, root)["ready"]:
            state = "Ready for inference"
        elif ck_ok:
            state = "Checkpoint found"
        else:
            state = "Checkpoint missing"
        per_domain.append({"domain": dom, "dataset": ds, "checkpoint": _rel(ck, root) if ck else None, "checkpoint_present": ck_ok,
                           "ensemble_present": ens_ok, "state": state})
    if info is None or not info["source_exists"]:
        overall = "Not implemented"
    elif any(d["state"] == "Ready for inference" for d in per_domain):
        overall = "Ready for inference"
    elif any(d["checkpoint_present"] for d in per_domain):
        overall = "Checkpoint found"
    elif per_domain:
        overall = "Checkpoint missing"
    else:
        overall = "Configured"
    meta = MODEL_INFO.get(model, {})
    return {"key": model, "display": meta.get("display", model), "family": meta.get("family", "—"),
            "role": meta.get("role", ""), "summary": meta.get("summary", ""),
            "code_exists": bool(info and info["source_exists"]), "registered": info is not None,
            "timm_name": (info or {}).get("timm_name"), "source": (info or {}).get("source"),
            "configured": bool(per_domain), "domains": per_domain, "overall": overall}


def all_model_status(root: Path = ROOT) -> List[Dict[str, Any]]:
    order = ["efficientnet", "convnext", "swin", "vit", "beit"]
    keys = order + [k for k in registered_models(root) if k not in order]
    return [model_status(k, root) for k in keys]


# --------------------------------------------------------------------------- pipeline stages
def pipeline_stages(root: Path = ROOT) -> List[Dict[str, Any]]:
    """The conceptual flow, each stage verified against the source tree. `implemented` = code exists;
    `artifacts_ready` = the trained artefacts needed at run time are on disk."""
    pipe = _read(root / "src/inference/pipeline.py")
    pre = _read(root / "src/data/preprocessing.py")
    dom = _read(root / "src/data/domain.py")
    cal = _read(root / "src/ensemble/calibration.py")
    gat = _read(root / "src/ensemble/gating.py")
    base = load_top_config(root)
    table = pipeline_table(root)
    any_ens = any(ensemble_path(root, p["dataset"]).is_file() for p in table.values() if p.get("dataset"))
    n_models = len(registered_models(root))
    any_member = any(checkpoint_path(root, p["dataset"], m).is_file() for p in table.values() if p.get("dataset") for m in p["models"])
    dc = (base.get("inference", {}).get("domain_classifier") or {})
    dom_ck = root / (dc.get("checkpoint") or "")
    return [
        {"name": "Image", "detail": "Corruption check and RGB conversion before analysis.",
         "implemented": "is_corrupted" in pipe and "def is_corrupted" in pre, "artifacts_ready": True},
        {"name": "Quality check", "detail": "Blur, brightness, contrast and size heuristics (not clinically validated).",
         "implemented": "check_image_quality" in pipe and "def check_image_quality" in pre, "artifacts_ready": True},
        {"name": "Domain routing", "detail": "Manual selection by default; automatic routing needs a trained domain classifier.",
         "implemented": "class DomainClassifier" in dom, "artifacts_ready": True,
         "note": f"Mode: {dc.get('mode', 'manual')}" + ("; domain classifier checkpoint present" if dom_ck.is_file() else "; no domain classifier checkpoint")},
        {"name": "Individual models", "detail": f"{n_models} registered backbones, each with its own classification head.",
         "implemented": n_models > 0, "artifacts_ready": any_member},
        {"name": "Calibration", "detail": "Per-model temperature scaling fitted on validation data only.",
         "implemented": "temperature" in cal.lower() and "softmax_np" in pipe, "artifacts_ready": any_ens},
        {"name": "Adaptive weighting", "detail": "Gating network produces per-image model weights; static and stacking fusion are alternatives.",
         "implemented": "class GatingNetwork" in gat and "gated_fusion" in pipe, "artifacts_ready": any_ens},
        {"name": "Final research output", "detail": "Fused class probabilities, uncertainty review flag and explanation map.",
         "implemented": "UNCERTAIN_LABEL" in pipe and "explain(" in pipe, "artifacts_ready": any_ens},
    ]


# --------------------------------------------------------------------------- datasets & evaluation
DATASET_META = {
    "laryngeal": {"name": "Laryngeal image dataset", "kind": "Laryngoscopic tissue patches", "reference": "github.com/Hafizrna/laryngeal-dataset"},
    "oral": {"name": "Annotated oral cavity images", "kind": "Clinical oral photographs", "reference": "Zenodo 10.5281/zenodo.10664056"},
    "multi_oscc": {"name": "Multi-OSCC histopathology", "kind": "Whole-slide derived histopathology images", "reference": "github.com/guanjinquan/OSCC-PathologyImageDataset"},
}


def _eval_files(root: Path, ds: str) -> Dict[str, Optional[Path]]:
    m = root / "results" / "metrics"
    t, v, b = m / f"{ds}_test_model_comparison.csv", m / f"{ds}_val_model_comparison.csv", m / f"{ds}_best_validated.json"
    return {"test": t if t.is_file() else None, "val": v if v.is_file() else None, "best": b if b.is_file() else None}


def dataset_status(root: Path = ROOT) -> List[Dict[str, Any]]:
    out = []
    for dom, pl in pipeline_table(root).items():
        ds = pl.get("dataset")
        if not ds:
            continue
        data_root = root / (pl.get("data_root") or "")
        has_local = bool(pl.get("data_root")) and _has_files(data_root)
        manifest = root / "data" / "metadata" / f"{ds}_manifest.csv"
        split_dir = root / "data" / "splits" / ds
        split_counts = {s: _count_rows(split_dir / f"{s}.csv") for s in SPLITS}
        splits_ready = all(c is not None for c in split_counts.values())
        ev = _eval_files(root, ds)
        has_eval = ev["test"] is not None
        meta = DATASET_META.get(ds, {"name": ds, "kind": "—", "reference": "—"})
        if has_eval:
            primary = "Evaluation available"
        elif has_local:
            primary = "Evaluation pending"
        else:
            primary = "Not downloaded"
        out.append({"id": ds, "domain": dom, "name": meta["name"], "kind": meta["kind"], "reference": meta["reference"],
                    "configured": pl.get("config_exists", False), "config": pl["config"], "adapter": pl.get("adapter"),
                    "class_names": pl.get("class_names", []), "tasks": pl.get("tasks"), "data_root": pl.get("data_root"),
                    "available_locally": has_local, "manifest_rows": _count_rows(manifest), "manifest_present": manifest.is_file(),
                    "splits_ready": splits_ready, "split_counts": split_counts, "evaluation": has_eval, "primary_status": primary,
                    "pipeline_models": pl["models"], "ensemble_present": ensemble_path(root, ds).is_file(),
                    "members_present": [m for m in pl["models"] if checkpoint_path(root, ds, m).is_file()]})
    return out


def optional_datasets(root: Path = ROOT) -> List[Dict[str, Any]]:
    """Datasets that are mentioned by the code but have no pipeline config (currently OCELOT)."""
    ds_src = _read(root / "src/data/datasets.py")
    adapter = '"ocelot"' in ds_src
    return [{"id": "ocelot", "name": "OCELOT (optional)", "kind": "Cell and tissue annotations",
             "reference": "Zenodo 8417503", "configured": False, "adapter_present": adapter,
             "note": "Not a cancer-classification dataset: classification training on it is refused by the repository."}]


def load_metrics(root: Path, dataset: str, split: str = "test") -> Optional[pd.DataFrame]:
    path = _eval_files(root, dataset).get(split)
    if path is None:
        return None
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001 - unreadable file is reported as "not available", not fabricated
        return None


def load_best_validated(root: Path, dataset: str) -> Optional[Dict[str, Any]]:
    path = _eval_files(root, dataset)["best"]
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def evaluation_plots(root: Path, dataset: str) -> Dict[str, List[Path]]:
    """Plots written by the evaluation runner for this dataset (confusion matrices, ROC/PR, reliability)."""
    res = root / "results"
    groups = {"Confusion matrices": res / "confusion_matrices", "ROC and PR curves": res / "roc_curves", "Calibration": res / "calibration"}
    return {label: sorted(d.glob(f"{dataset}_*.png")) for label, d in groups.items() if d.is_dir() and any(d.glob(f"{dataset}_*.png"))}


def available_scripts(root: Path = ROOT) -> Dict[str, bool]:
    return {n: (root / "scripts" / f"{n}.py").is_file() for n in ("fit_ensemble", "evaluate", "make_splits", "prepare_datasets", "check_data_leakage")}


# --------------------------------------------------------------------------- overall system status
@dataclass
class SystemStatus:
    level: str                      # ready | partial | not_ready
    label: str                      # short header text
    detail: str                     # tooltip text
    ready_domains: List[str] = field(default_factory=list)
    checkpoint_count: int = 0
    missing_dependencies: List[str] = field(default_factory=list)


def system_status(root: Path = ROOT) -> SystemStatus:
    deps = dependency_report()
    missing_deps = [n for n in ("torch", "timm", "cv2") if not deps.get(n)]
    ready, n_ck = [], 0
    try:
        table = pipeline_table(root)
        for dom in table:
            if domain_readiness(dom, root)["ready"]:
                ready.append(dom)
        n_ck = sum(1 for p in table.values() if p.get("dataset") for m in p["models"] if checkpoint_path(root, p["dataset"], m).is_file())
    except Exception as exc:  # noqa: BLE001 - a broken config must be visible, not hidden
        return SystemStatus("not_ready", "Configuration error", f"Could not read pipeline configuration: {exc}", [], 0, missing_deps)
    if missing_deps:
        return SystemStatus("not_ready", "Dependencies missing", "Missing Python packages: " + ", ".join(missing_deps), ready, n_ck, missing_deps)
    if len(ready) == len(DOMAINS):
        return SystemStatus("ready", "Inference ready", "All three domain pipelines have trained checkpoints and fitted ensembles.", ready, n_ck)
    if ready:
        return SystemStatus("partial", f"{len(ready)} of {len(DOMAINS)} pipelines ready", "Ready: " + ", ".join(ready), ready, n_ck)
    return SystemStatus("not_ready", "Checkpoints not installed", "No trained ensemble is installed, so real inference is unavailable.", ready, n_ck)
