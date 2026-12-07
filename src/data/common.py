"""Shared container for windowed EEG data, used by both datasets."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EEGData:
    """Windowed EEG with per-window metadata.

    X        : (n_windows, n_channels, n_times) float32, microvolts
    y        : (n_windows,) int class labels
    subject  : (n_windows,) int subject id
    session  : (n_windows,) int session id (1 for GAMEEMO)
    recording: (n_windows,) str id of the continuous block the window came from
               (Hinss: subject-session-condition, GAMEEMO: subject-game)
    order    : (n_windows,) int position of the window inside its recording
    """

    X: np.ndarray
    y: np.ndarray
    subject: np.ndarray
    session: np.ndarray
    recording: np.ndarray
    order: np.ndarray
    ch_names: list[str]
    sfreq: float
    class_names: list[str]
    dataset: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "EEGData":
        return EEGData(
            X=self.X[mask], y=self.y[mask], subject=self.subject[mask],
            session=self.session[mask], recording=self.recording[mask],
            order=self.order[mask], ch_names=list(self.ch_names), sfreq=self.sfreq,
            class_names=list(self.class_names), dataset=self.dataset,
            extra={k: (v[mask] if isinstance(v, np.ndarray) and len(v) == len(self.y) else v)
                   for k, v in self.extra.items()},
        )

    def pick_channels(self, names: list[str]) -> "EEGData":
        idx = [self.ch_names.index(n) for n in names]
        out = self.subset(np.ones(len(self), dtype=bool))
        out.X = np.ascontiguousarray(self.X[:, idx, :])
        out.ch_names = list(names)
        return out

    def summary(self) -> str:
        counts = np.bincount(self.y, minlength=len(self.class_names))
        return (f"{self.dataset}: X{self.X.shape} @ {self.sfreq:g} Hz, "
                f"{len(np.unique(self.subject))} subjects, class counts {counts.tolist()}")


def concat(parts: list[EEGData]) -> EEGData:
    """Stack windows of ONE dataset. The two datasets differ in channels, sampling
    rate, reference and hardware, so mixing them here is always a bug: they are only
    combined at the decision level (src/fusion.py)."""
    first = parts[0]
    for p in parts[1:]:
        if (p.dataset, p.sfreq, list(p.ch_names), list(p.class_names)) != (
                first.dataset, first.sfreq, list(first.ch_names), list(first.class_names)):
            raise ValueError(f"cannot concatenate {p.dataset} ({len(p.ch_names)} ch @ {p.sfreq:g} Hz) "
                             f"with {first.dataset} ({len(first.ch_names)} ch @ {first.sfreq:g} Hz)")
    extra_keys = [k for k, v in first.extra.items() if isinstance(v, np.ndarray)]
    return EEGData(
        X=np.concatenate([p.X for p in parts]),
        y=np.concatenate([p.y for p in parts]),
        subject=np.concatenate([p.subject for p in parts]),
        session=np.concatenate([p.session for p in parts]),
        recording=np.concatenate([p.recording for p in parts]),
        order=np.concatenate([p.order for p in parts]),
        ch_names=list(first.ch_names), sfreq=first.sfreq,
        class_names=list(first.class_names), dataset=first.dataset,
        extra={k: np.concatenate([p.extra[k] for p in parts]) for k in extra_keys},
    )


def window_samples(sfreq: float) -> int:
    """Samples in one window at ``sfreq`` (2 s -> 500 @ 250 Hz, 256 @ 128 Hz)."""
    from ..config import CFG

    return int(round(CFG["window"]["length_s"] * sfreq))


def check_window(data: EEGData) -> EEGData:
    """Assert the shared window contract: (n, channels, length_s * sfreq)."""
    n_t = window_samples(data.sfreq)
    if data.X.ndim != 3 or data.X.shape[1] != len(data.ch_names) or data.X.shape[2] != n_t:
        raise ValueError(f"{data.dataset}: expected windows (n, {len(data.ch_names)}, {n_t}), got {data.X.shape}")
    return data
