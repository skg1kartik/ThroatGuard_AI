"""Confusion matrix, ROC and precision-recall curves."""
from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion_matrix(y, pred, class_names: List[str], path, title="", normalize=True):
    K = len(class_names)
    cm = confusion_matrix(y, pred, labels=list(range(K))).astype(float)
    shown = cm / cm.sum(1, keepdims=True).clip(1) if normalize else cm
    fig, ax = plt.subplots(figsize=(1.2 * K + 3, 1.0 * K + 3))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set(xticks=range(K), yticks=range(K), xticklabels=class_names, yticklabels=class_names,
           xlabel="predicted", ylabel="true", title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", color="white" if shown[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax)
    _save(fig, path)


def plot_roc(y, probs, class_names: List[str], path, title=""):
    K = len(class_names)
    fig, ax = plt.subplots(figsize=(5, 5))
    ks = [1] if K == 2 else range(K)
    for k in ks:
        yk = (y == k).astype(int)
        if 0 < yk.sum() < len(yk):
            fpr, tpr, _ = roc_curve(yk, probs[:, k])
            ax.plot(fpr, tpr, label=f"{class_names[k]} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="1 - specificity", ylabel="sensitivity", title=title)
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_pr(y, probs, class_names: List[str], path, title=""):
    K = len(class_names)
    fig, ax = plt.subplots(figsize=(5, 5))
    ks = [1] if K == 2 else range(K)
    for k in ks:
        yk = (y == k).astype(int)
        if yk.sum() > 0:
            p, r, _ = precision_recall_curve(yk, probs[:, k])
            ax.plot(r, p, label=class_names[k])
    ax.set(xlabel="recall", ylabel="precision", title=title)
    ax.legend(fontsize=8)
    _save(fig, path)
