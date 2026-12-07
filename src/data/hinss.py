"""Hinss 2021 (NEMAR nm000343) workload data: MATB-II easy / medium / difficult only.

Reads the original EEGLAB epochs from ``sourcedata/P??/S{1,2}/eeg/`` (read-only),
keeps the three MATB conditions, and caches one .npz per subject-session at
250 Hz plus a 128 Hz copy for the deep models.

Raw files -> cache:
    alldata_sbjXX_sessY_MATB{easy,med,diff}.set  (149, 61, 500) each, volts, average reference
        -> cache/hinss/sub-XX_ses-Y_250hz.npz    X (447, 61, 500) float32 uV, condition, start_s
        -> cache/hinss/sub-XX_ses-Y_128hz.npz    X (447, 61, 256) float32 uV
Each condition is one ~5 min block of back-to-back 2 s epochs (checked against the
BIDS events.tsv: 2.000 s onsets, no gaps), so one epoch = one 2 s window and the hop
is 2 s. No re-filtering, ICA or re-referencing: the authors already did that.

Labels are assigned at load time from the cached condition index, per task:
    workload      : easy / medium / difficult (3 classes)
    workload_high : not_high (easy + medium) / high (difficult) -- what the joint-state rule needs
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ..config import CFG, dataset_dir, fingerprint
from .common import EEGData, check_window, concat

H = CFG["hinss"]
CACHE = CFG["cache_dir"] / "hinss"
TASKS = list(H["tasks"])
CACHE_VERSION = 2  # bump when the cache layout changes


def _cache_fp() -> str:
    return fingerprint(CACHE_VERSION, H["conditions"], H["sfreq"], H["sfreq_eegnet"], CFG["window"])


def _source_dir() -> Path:
    return dataset_dir("hinss")


def available_subjects() -> list[int]:
    return sorted(int(p.name[1:]) for p in _source_dir().glob("P[0-9][0-9]") if p.is_dir())


def _cache_path(subject: int, session: int, sfreq: int) -> Path:
    return CACHE / f"sub-{subject:02d}_ses-{session}_{sfreq}hz.npz"


def _cache_ok(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            return "fp" in z and str(z["fp"]) == _cache_fp()
    except (OSError, ValueError):  # truncated or corrupt file
        return False


def _read_set(path: Path) -> tuple[np.ndarray, list[str], float]:
    import mne

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        epochs = mne.read_epochs_eeglab(str(path), verbose="ERROR")
    X = epochs.get_data(copy=True) * 1e6  # volts -> microvolts
    return X.astype(np.float32), list(epochs.ch_names), float(epochs.info["sfreq"])


def build_cache(subject: int, session: int, overwrite: bool = False) -> None:
    out250 = _cache_path(subject, session, H["sfreq"])
    out128 = _cache_path(subject, session, H["sfreq_eegnet"])
    if _cache_ok(out250) and _cache_ok(out128) and not overwrite:
        return
    if CFG["window"]["hop_s"] != CFG["window"]["length_s"]:
        raise ValueError("Hinss is distributed as back-to-back 2 s epochs: window.hop_s must equal length_s")
    CACHE.mkdir(parents=True, exist_ok=True)
    eeg_dir = _source_dir() / f"P{subject:02d}" / f"S{session}" / "eeg"
    n_t = int(round(CFG["window"]["length_s"] * H["sfreq"]))
    Xs, conds, recs, orders, ch_ref = [], [], [], [], None
    for cond, label in H["conditions"].items():
        path = eeg_dir / f"alldata_sbj{subject:02d}_sess{session}_{cond}.set"
        X, ch_names, sfreq = _read_set(path)
        if sfreq != H["sfreq"]:
            raise ValueError(f"{path.name}: expected {H['sfreq']} Hz, got {sfreq}")
        if X.shape[1:] != (H["n_channels"], n_t):
            raise ValueError(f"{path.name}: expected epochs of ({H['n_channels']}, {n_t}), got {X.shape[1:]}")
        if ch_ref is None:
            ch_ref = ch_names
        elif ch_names != ch_ref:
            raise ValueError(f"{path.name}: channel order differs between conditions")
        Xs.append(X)
        conds.append(np.full(len(X), label))
        recs.append(np.full(len(X), f"s{subject:02d}_ses{session}_{cond}"))
        orders.append(np.arange(len(X)))
    X = np.concatenate(Xs)
    order = np.concatenate(orders)
    meta = dict(condition=np.concatenate(conds).astype(np.int64), recording=np.concatenate(recs),
                order=order, start_s=(order * CFG["window"]["hop_s"]).astype(np.float64),
                ch_names=np.array(ch_ref), fp=np.array(_cache_fp()))
    _atomic_savez(out250, X=X, sfreq=H["sfreq"], **meta)
    # 250 -> 128 Hz is the rational factor 64/125; data is already low-passed at 40 Hz.
    X128 = resample_poly(X, 64, 125, axis=-1).astype(np.float32)
    _atomic_savez(out128, X=X128, sfreq=H["sfreq_eegnet"], **meta)


def _atomic_savez(path: Path, **arrays) -> None:
    """Write to a temp file and rename, so an interrupted write never leaves a corrupt cache."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def task_labels(condition: np.ndarray, task: str) -> tuple[np.ndarray, list[str]]:
    if task not in H["tasks"]:
        raise ValueError(f"hinss task must be one of {TASKS}")
    t = H["tasks"][task]
    return np.asarray(t["map"], dtype=np.int64)[condition], list(t["classes"])


def load(subjects: list[int] | None = None, sessions: list[int] | None = None,
         sfreq: int | None = None, channels: list[str] | None = None,
         task: str = "workload") -> EEGData:
    """Load cached Hinss data. ``sfreq`` is 250 (classical) or 128 (EEGNet / ShallowNet)."""
    subjects = subjects or available_subjects()
    sessions = sessions or H["sessions"]
    sfreq = sfreq or H["sfreq"]
    parts = []
    for s in subjects:
        for ses in sessions:
            path = _cache_path(s, ses, sfreq)
            if not _cache_ok(path):
                build_cache(s, ses, overwrite=True)
            with np.load(path, allow_pickle=False) as z:
                n = len(z["condition"])
                y, class_names = task_labels(z["condition"], task)
                parts.append(EEGData(
                    X=z["X"], y=y, subject=np.full(n, s), session=np.full(n, ses),
                    recording=z["recording"].astype(str), order=z["order"],
                    ch_names=[str(c) for c in z["ch_names"]], sfreq=float(z["sfreq"]),
                    class_names=class_names, dataset="hinss",
                    extra={"condition": z["condition"], "start_s": z["start_s"]}))
    data = concat(parts)
    if channels:
        data = data.pick_channels(channels)
    return check_window(data)
