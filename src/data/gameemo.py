"""GAMEEMO (Mendeley b3pn4kwpmn v3) emotion data.

Raw files -> cache (raw files are only read):
    (S??)/Preprocessed EEG Data/.csv format/S??G?AllChannels.csv  (38252, 14) @128 Hz
      1. keep the first 14 columns (trailing comma adds an empty 15th)
      2. zero-phase FIR band-pass 1-45 Hz on the whole 5-minute recording
      3. 50 Hz notch
      4. cut non-overlapping 2 s windows (256 samples) -> 149 per recording
      5. reject windows with peak-to-peak > 150 uV on any channel
    -> cache/gameemo/sub-XX.npz  X (n, 14, 256) float32 uV, game, valence, order
    -> cache/gameemo/rejection_log.csv
Subjects that lose more than half their windows are excluded at load time.
No scaling here: scaling is a harness option.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CFG
from .common import EEGData, concat

G = CFG["gameemo"]
CACHE = CFG["cache_dir"] / "gameemo"
LOG_PATH = CACHE / "rejection_log.csv"
GAME_KEYS = list(G["games"].keys())  # G1..G4


def _root() -> Path:
    return CFG["data_root"] / G["subdir"]


def recording_files() -> dict[int, dict[str, Path]]:
    """Map subject -> game -> csv path. The glob is anchored at the top-level
    (S??) folders so the stray nested copy (S28)/(S26)/ is never matched."""
    out: dict[int, dict[str, Path]] = {}
    for subj_dir in sorted(_root().glob("(S[0-9][0-9])")):
        sid = int(subj_dir.name[2:4])
        csv_dir = subj_dir / "Preprocessed EEG Data" / ".csv format"
        for f in sorted(csv_dir.glob("S[0-9][0-9]G[1-4]AllChannels.csv")):
            m = re.match(r"S(\d\d)(G[1-4])AllChannels\.csv", f.name)
            if m and int(m.group(1)) == sid:
                out.setdefault(sid, {})[m.group(2)] = f
    return out


def available_subjects() -> list[int]:
    return sorted(recording_files())


def _cache_path(subject: int) -> Path:
    return CACHE / f"sub-{subject:02d}.npz"


def _clean(raw: np.ndarray, sfreq: float) -> np.ndarray:
    import mne

    x = raw.T.astype(np.float64)  # (channels, samples)
    lo, hi = G["bandpass"]
    x = mne.filter.filter_data(x, sfreq, lo, hi, method="fir", phase="zero",
                               fir_design="firwin", verbose="ERROR")
    x = mne.filter.notch_filter(x, sfreq, G["notch"], method="fir", phase="zero",
                                verbose="ERROR")
    return x


def build_cache(subject: int, files: dict[str, Path], overwrite: bool = False) -> list[dict]:
    out = _cache_path(subject)
    if out.exists() and not overwrite:
        return []
    CACHE.mkdir(parents=True, exist_ok=True)
    sfreq = G["sfreq"]
    win = int(round(G["window_s"] * sfreq))
    Xs, games, orders, log = [], [], [], []
    for game in GAME_KEYS:
        df = pd.read_csv(files[game])
        raw = df.iloc[:, :14].to_numpy()
        if list(df.columns[:14]) != G["channels"]:
            raise ValueError(f"{files[game].name}: unexpected column order {list(df.columns[:14])}")
        x = _clean(raw, sfreq)
        n_win = x.shape[1] // win
        w = x[:, : n_win * win].reshape(len(G["channels"]), n_win, win).transpose(1, 0, 2)
        ptp = w.max(axis=-1) - w.min(axis=-1)
        keep = (ptp <= G["reject_ptp_uv"]).all(axis=1)
        Xs.append(w[keep].astype(np.float32))
        games.append(np.full(keep.sum(), int(game[1]) - 1))
        orders.append(np.flatnonzero(keep))
        log.append(dict(subject=subject, game=game, windows=n_win, kept=int(keep.sum()),
                        rejected=int((~keep).sum())))
    game_arr = np.concatenate(games).astype(np.int64)
    valence = np.array([G["valence"][GAME_KEYS[g]] for g in game_arr], dtype=np.int64)
    np.savez(out, X=np.concatenate(Xs), game=game_arr, valence=valence,
             order=np.concatenate(orders), ch_names=np.array(G["channels"]), sfreq=sfreq)
    return log


def build_all(overwrite: bool = False) -> pd.DataFrame:
    files = recording_files()
    rows = []
    for sid, f in files.items():
        if len(f) != 4:
            raise ValueError(f"S{sid:02d}: expected 4 games, found {sorted(f)}")
        rows += build_cache(sid, f, overwrite=overwrite)
    if rows:
        new = pd.DataFrame(rows)
        if LOG_PATH.exists() and not overwrite:
            old = pd.read_csv(LOG_PATH)
            new = pd.concat([old[~old.subject.isin(new.subject)], new])
        new.sort_values(["subject", "game"]).to_csv(LOG_PATH, index=False)
    return pd.read_csv(LOG_PATH)


def excluded_subjects() -> list[int]:
    if not LOG_PATH.exists():
        return []
    log = pd.read_csv(LOG_PATH).groupby("subject")[["windows", "rejected"]].sum()
    frac = log.rejected / log.windows
    return sorted(int(s) for s in frac[frac > G["max_reject_fraction"]].index)


def load(subjects: list[int] | None = None, target: str = "valence",
         channels: list[str] | None = None, include_excluded: bool = False) -> EEGData:
    """Load cached GAMEEMO windows. ``target`` is 'valence' (2-class) or 'game' (4-class)."""
    files = recording_files()
    subjects = subjects or sorted(files)
    missing = [s for s in subjects if not _cache_path(s).exists()]
    for s in missing:
        rows = build_cache(s, files[s])
        if rows:  # append to the log
            df = pd.DataFrame(rows)
            if LOG_PATH.exists():
                old = pd.read_csv(LOG_PATH)
                df = pd.concat([old[~old.subject.isin(df.subject)], df])
            df.sort_values(["subject", "game"]).to_csv(LOG_PATH, index=False)
    if not include_excluded:
        drop = set(excluded_subjects())
        subjects = [s for s in subjects if s not in drop]
    if target == "valence":
        class_names = list(G["valence_names"])
    elif target == "game":
        class_names = [G["games"][g] for g in GAME_KEYS]
    else:
        raise ValueError("target must be 'valence' or 'game'")
    parts = []
    for s in subjects:
        z = np.load(_cache_path(s), allow_pickle=False)
        n = len(z["game"])
        rec = np.array([f"s{s:02d}_{GAME_KEYS[g]}" for g in z["game"]])
        parts.append(EEGData(
            X=z["X"], y=z[target], subject=np.full(n, s), session=np.ones(n, dtype=int),
            recording=rec, order=z["order"], ch_names=[str(c) for c in z["ch_names"]],
            sfreq=float(z["sfreq"]), class_names=class_names, dataset="gameemo",
            extra={"game": z["game"]}))
    data = concat(parts)
    if channels:
        data = data.pick_channels(channels)
    return data
