"""Phase 3 hand-off: load one saved fold model and turn a stream of 2 s windows
into smoothed state probabilities.

    window (ch, t) at the model's native rate
        ──► pick the model's channels by name ──► (no-gamma: 30 Hz low-pass)
        ──► features (band power) | covariance (ts_lr, mdm) | raw (eegnet, shallow)
        ──► model.predict_proba ──► p_t
    smoothed_t = alpha * p_t + (1 - alpha) * smoothed_{t-1}        (EMA)
    state = argmax(smoothed_t) if max(smoothed_t) >= threshold else None

One predictor per dataset/model: a Hinss workload model gets Hinss windows (61 ch,
250 Hz for classical / 128 Hz for deep models), a GAMEEMO model gets GAMEEMO windows
(14 ch, 128 Hz). Their outputs meet only in the fusion layer.

Demo rule: replay subject X only through the model of fold X (trained without X).

Calibration-based variants (subject-calibrated scaling, re-centering, EA) need a
calibration recording from the user first and are rejected here.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import CFG
from .data.common import window_samples
from .features import band_power_features, covariances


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
            self.ch_names, self.sfreq = list(info["ch_names"]), float(info["sfreq"])
            self.class_names = list(info["class_names"])
            self.fold = info.get("fold")
        else:
            from . import checkpoint as ck
            from .models.eegnet import EEGNetClassifier

            st = ck.load(path)
            self.model = EEGNetClassifier(n_classes=st["hparams"]["n_outputs"]).load_state(st)
            run, self.input_kind = st["meta"]["run"], "raw"
            self.ch_names, self.sfreq = list(st["meta"]["ch_names"]), float(st["meta"]["sfreq"])
            self.class_names = list(st["meta"]["class_names"])
            self.fold = st["meta"].get("fold")
        if run.get("scaling") == "subject-calibrated" or run.get("align") or self.input_kind == "cov_aligned":
            raise NotImplementedError("calibration-based models need a calibration step first")
        self.dataset, self.no_gamma = run["dataset"], run.get("no_gamma", False)
        self.task = run.get("task") or ("workload" if self.dataset == "hinss" else "valence")
        self.n_times = window_samples(self.sfreq)
        hi = [n for n in ("high", "difficult") if n in self.class_names]
        self.high_index = self.class_names.index(hi[0]) if hi else None
        self.contract = CFG.get("contract_labels", {}).get(self.task, {})
        self.smoothed = None
        self.last_latency_ms = None

    def reset(self) -> None:
        """Call at every discontinuity (new recording, pause): EMA state must not carry over."""
        self.smoothed = None

    def prepare(self, window: np.ndarray, ch_names: list[str] | None = None) -> np.ndarray:
        """Check and reorder one window (channels, times) into the model's input space."""
        window = np.asarray(window, dtype=np.float32)
        if ch_names is not None:
            missing = [c for c in self.ch_names if c not in ch_names]
            if missing:
                raise ValueError(f"window lacks channels the model needs: {missing}")
            window = window[[list(ch_names).index(c) for c in self.ch_names]]
        if window.shape != (len(self.ch_names), self.n_times):
            raise ValueError(f"{self.dataset} model expects a ({len(self.ch_names)}, {self.n_times}) window "
                             f"at {self.sfreq:g} Hz, got {window.shape}")
        X = window[None]
        if self.no_gamma and self.input_kind != "features":
            from .transforms import lowpass

            X = lowpass(X, self.sfreq, 30.0)
        if self.input_kind == "features":
            X, _ = band_power_features(X, self.sfreq, self.ch_names, self.dataset, drop_gamma=self.no_gamma)
        elif self.input_kind == "cov":
            X = covariances(X)  # ts_lr / mdm were trained on precomputed OAS covariances
        return X

    def predict_proba(self, window: np.ndarray, ch_names: list[str] | None = None) -> np.ndarray:
        """Unsmoothed class probabilities for one window (channels, times)."""
        return np.asarray(self.model.predict_proba(self.prepare(window, ch_names))[0], dtype=float)

    def update(self, window: np.ndarray, ch_names: list[str] | None = None) -> dict:
        t0 = time.perf_counter()
        p = self.predict_proba(window, ch_names)
        self.smoothed = p if self.smoothed is None else self.alpha * p + (1 - self.alpha) * self.smoothed
        self.last_latency_ms = 1000 * (time.perf_counter() - t0)
        k = int(self.smoothed.argmax())
        state = k if self.smoothed[k] >= self.threshold else None
        name = self.class_names[k]
        return {"proba": p.tolist(), "smoothed": self.smoothed.tolist(),
                "state": state, "class_name": name if state is not None else None,
                "contract_label": self.contract.get(name, name) if state is not None else "unknown",
                "confidence": float(self.smoothed[k]),
                "p_high": float(self.smoothed[self.high_index]) if self.high_index is not None else None,
                "latency_ms": self.last_latency_ms}
