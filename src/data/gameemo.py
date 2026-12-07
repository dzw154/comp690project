"""GAMEEMO (Mendeley b3pn4kwpmn v3) emotion data.

Raw files -> cache (raw files are only read):
    (S??)/Preprocessed EEG Data/.csv format/S??G?AllChannels.csv  (38252, 14) @128 Hz
      1. keep the first 14 columns (trailing comma adds an empty 15th)
      2. zero-phase FIR band-pass 1-45 Hz on the whole 5-minute recording (offline:
         it uses future samples; disclose this for replay/real-time claims)
      3. 50 Hz notch (redundant after the 45 Hz low-pass; kept for cache compatibility)
      4. cut 2 s windows (256 samples) every window.hop_s seconds -> 149 per recording at a 2 s hop
      5. reject windows with peak-to-peak > 150 uV on any channel
    -> cache/gameemo/sub-XX.npz  X (n, 14, 256) float32 uV, game, order, start_s
    -> cache/gameemo/rejection_log.csv
Subjects that lose more than half their windows are excluded at load time.
No scaling here: scaling is a harness option.

Labels are assigned at load time from the game index, per task (config gameemo.tasks):
    valence : negative (G1 boring, G3 horror) / positive (G2 calm, G4 funny)
    arousal : low (G1, G2) / high (G3, G4)
    game    : the 4 games
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CFG, dataset_dir, fingerprint
from .common import EEGData, check_window, concat

G = CFG["gameemo"]
CACHE = CFG["cache_dir"] / "gameemo"
LOG_PATH = CACHE / "rejection_log.csv"
GAME_KEYS = list(G["games"].keys())  # G1..G4
TASKS = list(G["tasks"])
CACHE_VERSION = 2


def _cache_fp() -> str:
    keys = ("channels", "sfreq", "bandpass", "notch", "reject_ptp_uv")
    return fingerprint(CACHE_VERSION, {k: G[k] for k in keys}, CFG["window"])


def _root() -> Path:
    return dataset_dir("gameemo")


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


def _cache_ok(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            return "fp" in z and str(z["fp"]) == _cache_fp()
    except (OSError, ValueError):
        return False


def _clean(raw: np.ndarray, sfreq: float) -> np.ndarray:
    import mne

    x = raw.T.astype(np.float64)  # (channels, samples)
    lo, hi = G["bandpass"]
    x = mne.filter.filter_data(x, sfreq, lo, hi, method="fir", phase="zero",
                               fir_design="firwin", verbose="ERROR")
    x = mne.filter.notch_filter(x, sfreq, G["notch"], method="fir", phase="zero",
                                verbose="ERROR")
    return x


def _windows(x: np.ndarray, win: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """(channels, samples) -> windows (n, channels, win) and their start samples.
    Windows never cross the recording's end; one recording = one game block."""
    starts = np.arange(0, x.shape[1] - win + 1, hop)
    idx = starts[:, None] + np.arange(win)[None]
    return x[:, idx].transpose(1, 0, 2), starts


def build_cache(subject: int, files: dict[str, Path], overwrite: bool = False) -> list[dict]:
    out = _cache_path(subject)
    if _cache_ok(out) and not overwrite:
        return []
    CACHE.mkdir(parents=True, exist_ok=True)
    sfreq = G["sfreq"]
    win = int(round(CFG["window"]["length_s"] * sfreq))
    hop = int(round(CFG["window"]["hop_s"] * sfreq))
    Xs, games, orders, starts, log = [], [], [], [], []
    for game in GAME_KEYS:
        df = pd.read_csv(files[game])
        raw = df.iloc[:, :14].to_numpy()
        if list(df.columns[:14]) != G["channels"]:
            raise ValueError(f"{files[game].name}: unexpected column order {list(df.columns[:14])}")
        x = _clean(raw, sfreq)
        w, st = _windows(x, win, hop)
        ptp = w.max(axis=-1) - w.min(axis=-1)
        keep = (ptp <= G["reject_ptp_uv"]).all(axis=1)
        Xs.append(w[keep].astype(np.float32))
        games.append(np.full(keep.sum(), int(game[1]) - 1))
        orders.append(np.flatnonzero(keep))
        starts.append(st[keep] / sfreq)
        log.append(dict(subject=subject, game=game, windows=len(w), kept=int(keep.sum()),
                        rejected=int((~keep).sum())))
    _atomic_savez(out, X=np.concatenate(Xs), game=np.concatenate(games).astype(np.int64),
                  order=np.concatenate(orders), start_s=np.concatenate(starts).astype(np.float64),
                  ch_names=np.array(G["channels"]), sfreq=sfreq, fp=np.array(_cache_fp()))
    return log


def _atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def update_log(rows: list[dict]) -> None:
    """Merge new per-recording rejection rows into rejection_log.csv."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    if LOG_PATH.exists():
        old = pd.read_csv(LOG_PATH)
        df = pd.concat([old[~old.subject.isin(df.subject)], df])
    df.sort_values(["subject", "game"]).to_csv(LOG_PATH, index=False)


def build_all(subjects: list[int] | None = None, overwrite: bool = False) -> pd.DataFrame:
    files = recording_files()
    rows = []
    for sid in subjects or sorted(files):
        if len(files[sid]) != 4:
            raise ValueError(f"S{sid:02d}: expected 4 games, found {sorted(files[sid])}")
        rows += build_cache(sid, files[sid], overwrite=overwrite)
    update_log(rows)
    return pd.read_csv(LOG_PATH)


def excluded_subjects() -> list[int]:
    if not LOG_PATH.exists():
        return []
    log = pd.read_csv(LOG_PATH).groupby("subject")[["windows", "rejected"]].sum()
    frac = log.rejected / log.windows
    return sorted(int(s) for s in frac[frac > G["max_reject_fraction"]].index)


def task_labels(game: np.ndarray, task: str) -> tuple[np.ndarray, list[str]]:
    if task not in G["tasks"]:
        raise ValueError(f"gameemo task must be one of {TASKS}")
    t = G["tasks"][task]
    return np.asarray(t["map"], dtype=np.int64)[game], list(t["classes"])


def load(subjects: list[int] | None = None, target: str = "valence",
         channels: list[str] | None = None, include_excluded: bool = False) -> EEGData:
    """Load cached GAMEEMO windows. ``target`` is a task in config gameemo.tasks."""
    files = recording_files()
    subjects = subjects or sorted(files)
    stale = [s for s in subjects if not _cache_ok(_cache_path(s))]
    if stale:
        build_all(stale, overwrite=True)
    if not include_excluded:
        drop = set(excluded_subjects())
        subjects = [s for s in subjects if s not in drop]
    parts = []
    for s in subjects:
        with np.load(_cache_path(s), allow_pickle=False) as z:
            n = len(z["game"])
            y, class_names = task_labels(z["game"], target)
            rec = np.array([f"s{s:02d}_{GAME_KEYS[g]}" for g in z["game"]])
            parts.append(EEGData(
                X=z["X"], y=y, subject=np.full(n, s), session=np.ones(n, dtype=int),
                recording=rec, order=z["order"], ch_names=[str(c) for c in z["ch_names"]],
                sfreq=float(z["sfreq"]), class_names=class_names, dataset="gameemo",
                extra={"game": z["game"], "start_s": z["start_s"]}))
    data = concat(parts)
    if channels:
        data = data.pick_channels(channels)
    return check_window(data)
