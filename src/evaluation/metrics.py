"""Classification metrics. Binary tasks report positive-class sensitivity/precision/F1; multi-class report macro averages."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)

from ..ensemble.calibration import brier_score, expected_calibration_error


def per_class_table(y: np.ndarray, pred: np.ndarray, class_names: List[str]) -> pd.DataFrame:
    K = len(class_names)
    cm = confusion_matrix(y, pred, labels=list(range(K)))
    rows = []
    for k in range(K):
        tp = cm[k, k]
        fn, fp = cm[k].sum() - tp, cm[:, k].sum() - tp
        tn = cm.sum() - tp - fn - fp
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        rows.append({"class": class_names[k], "support": int(cm[k].sum()), "precision": prec, "recall_sensitivity": rec,
                     "specificity": tn / (tn + fp) if tn + fp else np.nan,
                     "f1": 2 * prec * rec / (prec + rec) if prec and rec and not np.isnan(prec + rec) else np.nan})
    return pd.DataFrame(rows)


def compute_metrics(probs: np.ndarray, y: np.ndarray, class_names: List[str], positive_index: int = 1) -> Dict[str, float]:
    K = len(class_names)
    pred = probs.argmax(1)
    labels = list(range(K))
    present = [k for k in labels if (y == k).any()]
    pc = per_class_table(y, pred, class_names)
    m: Dict[str, float] = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
                           "balanced_accuracy": float(balanced_accuracy_score(y, pred))}
    if K == 2:
        pi = positive_index
        m["precision"] = float(precision_score(y, pred, pos_label=pi, zero_division=0))
        m["recall"] = float(recall_score(y, pred, pos_label=pi, zero_division=0))
        m["f1"] = float(f1_score(y, pred, pos_label=pi, zero_division=0))
        m["sensitivity"], m["specificity"] = float(pc.loc[pi, "recall_sensitivity"]), float(pc.loc[1 - pi, "recall_sensitivity"])
    else:
        m["precision"] = float(precision_score(y, pred, labels=present, average="macro", zero_division=0))
        m["recall"] = float(recall_score(y, pred, labels=present, average="macro", zero_division=0))
        m["f1"] = float(f1_score(y, pred, labels=present, average="macro", zero_division=0))
        m["sensitivity"] = float(np.nanmean(pc.loc[present, "recall_sensitivity"]))
        m["specificity"] = float(np.nanmean(pc.loc[present, "specificity"]))
    m["mcc"] = float(matthews_corrcoef(y, pred)) if len(np.unique(y)) > 1 or len(np.unique(pred)) > 1 else 0.0
    try:
        if K == 2:
            m["roc_auc"] = float(roc_auc_score(y, probs[:, positive_index]))
            m["pr_auc"] = float(average_precision_score(y, probs[:, positive_index]))
        else:
            oh = np.eye(K)[y]
            m["roc_auc"] = float(np.mean([roc_auc_score(oh[:, k], probs[:, k]) for k in present if 0 < oh[:, k].sum() < len(y)]))
            m["pr_auc"] = float(np.mean([average_precision_score(oh[:, k], probs[:, k]) for k in present]))
    except ValueError:
        m["roc_auc"] = m["pr_auc"] = float("nan")   # e.g. only one class present
    m["ece"] = expected_calibration_error(probs, y)
    m["brier"] = brier_score(probs, y)
    return m
