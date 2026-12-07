"""Fold metrics and summaries.

Per fold (one held-out subject under LOSO):
    label metrics   accuracy, balanced accuracy, macro precision/recall/F1, recall per class, confusion matrix
    probability     ECE (top-label, equal-width bins), multiclass Brier score, log loss
    high workload   precision/recall/F1 of "high" vs everything else (Hinss): what drives
                    false triggers (precision) and missed overload (recall) in the joint-state rule
Across folds: mean, SD, min (worst subject) of each scalar, pooled confusion matrix,
and accuracy-vs-coverage after a confidence threshold (pooled over all test windows).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score)

from .config import CFG

METRICS = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]
PROBA_METRICS = ["ece", "brier", "log_loss"]
HIGH_METRICS = ["high_precision", "high_recall", "high_f1"]


def fold_metrics(y_true, y_pred, n_classes: int) -> dict:
    labels = list(range(n_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_per_class": recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "precision_per_class": precision_score(y_true, y_pred, labels=labels, average=None,
                                               zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def ece(y_true, proba, n_bins: int | None = None) -> float:
    """Expected calibration error of the top-label confidence."""
    n_bins = n_bins or CFG["calibration"]["ece_bins"]
    conf, pred = proba.max(1), proba.argmax(1)
    correct = (pred == y_true).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def proba_metrics(y_true, proba, n_classes: int, high_class: int | None = None) -> dict:
    y_true = np.asarray(y_true)
    proba = np.clip(np.asarray(proba, dtype=float), 1e-7, 1.0)
    proba = proba / proba.sum(1, keepdims=True)
    onehot = np.eye(n_classes)[y_true]
    out = {
        "ece": ece(y_true, proba),
        "brier": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        "log_loss": float(log_loss(y_true, proba, labels=list(range(n_classes)))),
    }
    if high_class is not None:
        yt, yp = (y_true == high_class), (proba.argmax(1) == high_class)
        out["high_precision"] = float(precision_score(yt, yp, zero_division=0))
        out["high_recall"] = float(recall_score(yt, yp, zero_division=0))
        out["high_f1"] = float(f1_score(yt, yp, zero_division=0))
    return out


def coverage_curve(y_true, proba, thresholds=None) -> list[dict]:
    """Balanced accuracy on windows whose top probability >= threshold, and the
    fraction of windows that pass (coverage). Models the confidence gate in fusion."""
    thresholds = thresholds or CFG["calibration"]["coverage_thresholds"]
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    conf, pred = proba.max(1), proba.argmax(1)
    import warnings

    rows = []
    for t in thresholds:
        m = conf >= t
        with warnings.catch_warnings():  # a high threshold can leave a single class
            warnings.simplefilter("ignore", UserWarning)
            ba = float(balanced_accuracy_score(y_true[m], pred[m])) if m.sum() else None
        rows.append({"threshold": t, "coverage": float(m.mean()),
                     "balanced_accuracy": ba,
                     "accuracy": float((pred[m] == y_true[m]).mean()) if m.sum() else None})
    return rows


def summarize(folds: list[dict]) -> dict:
    out = {}
    keys = METRICS + [k for k in PROBA_METRICS + HIGH_METRICS if k in folds[0]["metrics"]]
    for m in keys:
        vals = np.array([f["metrics"][m] for f in folds], dtype=float)
        worst = int(np.argmin(vals)) if m not in ("ece", "brier", "log_loss") else int(np.argmax(vals))
        out[m] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                  "worst": float(vals[worst]), "worst_fold": folds[worst]["id"]}
    out["recall_per_class"] = np.mean([f["metrics"]["recall_per_class"] for f in folds], axis=0).tolist()
    out["confusion_matrix_pooled"] = np.sum([f["metrics"]["confusion_matrix"] for f in folds], axis=0).tolist()
    y = np.concatenate([f["y_true"] for f in folds])
    p = np.concatenate([np.asarray(f["proba"]) for f in folds])
    out["coverage"] = coverage_curve(y, p)
    out["inference_ms_per_window"] = float(np.mean([f["inference_ms_per_window"] for f in folds]))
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
