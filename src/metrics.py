"""Fold metrics and summaries."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)

METRICS = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]


def fold_metrics(y_true, y_pred, n_classes: int) -> dict:
    labels = list(range(n_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def summarize(folds: list[dict]) -> dict:
    out = {}
    for m in METRICS:
        vals = np.array([f["metrics"][m] for f in folds])
        out[m] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    out["confusion_matrix_pooled"] = np.sum([f["metrics"]["confusion_matrix"] for f in folds], axis=0).tolist()
    out["n_folds"] = len(folds)
    return out


def recording_level(folds: list[dict], n_classes: int) -> dict:
    """Majority vote over each recording's windows, pooled over all folds."""
    y_true, y_pred = [], []
    for f in folds:
        rec = np.array(f["recording"])
        yt, yp = np.array(f["y_true"]), np.array(f["y_pred"])
        for r in np.unique(rec):
            m = rec == r
            y_true.append(int(np.bincount(yt[m]).argmax()))
            y_pred.append(int(np.bincount(yp[m], minlength=n_classes).argmax()))
    res = fold_metrics(np.array(y_true), np.array(y_pred), n_classes)
    res["n_recordings"] = len(y_true)
    return res
