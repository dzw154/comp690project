"""Phase 3 hand-off (step 7, first version): load a saved fold model and turn a
stream of windows into smoothed state probabilities.

    window (ch, t) ──► model.predict_proba ──► p_t
    smoothed_t = alpha * p_t + (1 - alpha) * smoothed_{t-1}        (EMA)
    state = argmax(smoothed_t) if max(smoothed_t) >= threshold else None   (sustained-state rule)

The window must already be in the model's input space: band-power models take raw
windows here and compute features themselves; Riemannian/EEGNet take raw windows.
Calibration-based variants (subject-calibrated scaling, re-centering, EA) need a
calibration recording from the user first and are not handled here yet.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .features import band_power_features


class StatePredictor:
    def __init__(self, path: str | Path, alpha: float = 0.3, threshold: float = 0.6):
        path = Path(path)
        self.alpha, self.threshold = alpha, threshold
        if path.suffix == ".joblib":
            import joblib  # only load files this project wrote

            obj = joblib.load(path)
            info = obj["meta"] if obj.get("kind") == "epoch_logreg" else obj
            self.model = obj["pipeline"] if obj.get("kind") == "epoch_logreg" else obj["estimator"]
            run = info["run"]
            self.input_kind = info["input_kind"]
            self.ch_names, self.sfreq = info["ch_names"], info["sfreq"]
            self.class_names = info["class_names"]
        else:
            from . import checkpoint as ck
            from .models.eegnet import EEGNetClassifier

            st = ck.load(path)
            self.model = EEGNetClassifier(n_classes=st["hparams"]["n_outputs"]).load_state(st)
            run, self.input_kind = st["meta"]["run"], "raw"
            self.ch_names, self.sfreq = st["meta"].get("ch_names"), st["meta"].get("sfreq")
            self.class_names = st["meta"].get("class_names")
        if run.get("scaling") == "subject-calibrated" or run.get("align"):
            raise NotImplementedError("calibration-based models need a calibration step first")
        self.dataset, self.no_gamma = run["dataset"], run.get("no_gamma", False)
        self.smoothed = None
        self.last_latency_ms = None

    def reset(self) -> None:
        self.smoothed = None

    def predict_proba(self, window: np.ndarray) -> np.ndarray:
        """Unsmoothed class probabilities for one window (channels, times)."""
        X = window[None].astype(np.float32)
        if self.input_kind == "features":
            X, _ = band_power_features(X, self.sfreq, self.ch_names, self.dataset, drop_gamma=self.no_gamma)
        return self.model.predict_proba(X)[0]

    def update(self, window: np.ndarray) -> dict:
        t0 = time.perf_counter()
        p = self.predict_proba(window)
        self.smoothed = p if self.smoothed is None else self.alpha * p + (1 - self.alpha) * self.smoothed
        self.last_latency_ms = 1000 * (time.perf_counter() - t0)
        k = int(self.smoothed.argmax())
        return {"proba": p.tolist(), "smoothed": self.smoothed.tolist(),
                "state": k if self.smoothed[k] >= self.threshold else None,
                "latency_ms": self.last_latency_ms}
