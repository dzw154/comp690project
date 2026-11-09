"""Hinss 2021 (NEMAR nm000343) workload data.

Reads the original EEGLAB epochs from ``sourcedata/P??/S{1,2}/eeg/`` (read-only),
keeps the three MATB conditions, and caches one .npz per subject-session at
250 Hz plus a 128 Hz copy for EEGNet.

Raw files -> cache:
    alldata_sbjXX_sessY_MATB{easy,med,diff}.set  (149, 61, 500) each, volts
        -> cache/hinss/sub-XX_ses-Y_250hz.npz    X (447, 61, 500) float32 uV
        -> cache/hinss/sub-XX_ses-Y_128hz.npz    X (447, 61, 256) float32 uV
No re-filtering, ICA or re-referencing: the authors already did that.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ..config import CFG
from .common import EEGData, concat

H = CFG["hinss"]
CACHE = CFG["cache_dir"] / "hinss"


def _source_dir() -> Path:
    return CFG["data_root"] / H["subdir"]


def available_subjects() -> list[int]:
    return sorted(int(p.name[1:]) for p in _source_dir().glob("P[0-9][0-9]") if p.is_dir())


def _cache_path(subject: int, session: int, sfreq: int) -> Path:
    return CACHE / f"sub-{subject:02d}_ses-{session}_{sfreq}hz.npz"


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
    if out250.exists() and out128.exists() and not overwrite:
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    eeg_dir = _source_dir() / f"P{subject:02d}" / f"S{session}" / "eeg"
    Xs, ys, recs, orders, ch_ref = [], [], [], [], None
    for cond, label in H["conditions"].items():
        path = eeg_dir / f"alldata_sbj{subject:02d}_sess{session}_{cond}.set"
        X, ch_names, sfreq = _read_set(path)
        if sfreq != H["sfreq"]:
            raise ValueError(f"{path.name}: expected {H['sfreq']} Hz, got {sfreq}")
        if ch_ref is None:
            ch_ref = ch_names
        elif ch_names != ch_ref:
            raise ValueError(f"{path.name}: channel order differs between conditions")
        Xs.append(X)
        ys.append(np.full(len(X), label))
        recs.append(np.full(len(X), f"s{subject:02d}_ses{session}_{cond}"))
        orders.append(np.arange(len(X)))
    X = np.concatenate(Xs)
    meta = dict(y=np.concatenate(ys).astype(np.int64), recording=np.concatenate(recs),
                order=np.concatenate(orders), ch_names=np.array(ch_ref))
    _atomic_savez(out250, X=X, sfreq=H["sfreq"], **meta)
    # 250 -> 128 Hz is the rational factor 64/125; data is already low-passed at 40 Hz.
    X128 = resample_poly(X, 64, 125, axis=-1).astype(np.float32)
    _atomic_savez(out128, X=X128, sfreq=H["sfreq_eegnet"], **meta)


def _atomic_savez(path: Path, **arrays) -> None:
    """Write to a temp file and rename, so an interrupted write never leaves a corrupt cache."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def load(subjects: list[int] | None = None, sessions: list[int] | None = None,
         sfreq: int | None = None, channels: list[str] | None = None) -> EEGData:
    """Load cached Hinss data. ``sfreq`` is 250 (classical) or 128 (EEGNet)."""
    subjects = subjects or available_subjects()
    sessions = sessions or H["sessions"]
    sfreq = sfreq or H["sfreq"]
    parts = []
    for s in subjects:
        for ses in sessions:
            path = _cache_path(s, ses, sfreq)
            if not path.exists():
                build_cache(s, ses)
            z = np.load(path, allow_pickle=False)
            n = len(z["y"])
            parts.append(EEGData(
                X=z["X"], y=z["y"], subject=np.full(n, s), session=np.full(n, ses),
                recording=z["recording"].astype(str), order=z["order"],
                ch_names=[str(c) for c in z["ch_names"]], sfreq=float(z["sfreq"]),
                class_names=list(H["class_names"]), dataset="hinss"))
    data = concat(parts)
    if channels:
        data = data.pick_channels(channels)
    return data
