"""Scenario manifests and the prerecorded windows they replay.

A scenario pairs separate Hinss (workload) and GAMEEMO (emotion) recordings on one
constructed timeline. The pairing is simulated: different people, different sessions.

Windows come from the preprocessing caches (cache/hinss, cache/gameemo), the same
2 s windows the models were evaluated on. GAMEEMO windows rejected in preprocessing
(peak-to-peak > 150 uV) are absent from the cache; replay reports them as invalid.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from src.config import CFG

from .settings import SCENARIO_DIR

HINSS_SEGMENTS = {"easy": 0, "medium": 1, "diff": 2}
HINSS_LABELS = ["low", "medium", "high"]               # condition index -> contract workload label
GAMEEMO_GAMES = {"G1": 0, "G2": 1, "G3": 2, "G4": 3}
_VALENCE = CFG["gameemo"]["tasks"]["valence"]
GAMEEMO_LABELS = [_VALENCE["classes"][i] for i in _VALENCE["map"]]   # game index -> negative/positive
DATASET_IDS = {"workload": "hinss2021", "emotion": "gameemo"}


@dataclass
class Track:
    task: str                      # workload | emotion
    subject: int
    segment: str                   # Hinss easy|medium|diff, GAMEEMO G1..G4
    scenario_start_s: float
    source_offset_s: float = 0.0
    session: int = 1               # Hinss only

    @property
    def dataset_id(self) -> str:
        return DATASET_IDS[self.task]

    @property
    def participant_id(self) -> str:
        return f"hinss2021:sub-{self.subject}" if self.task == "workload" else f"gameemo:S{self.subject:02d}"

    @property
    def recording_id(self) -> str:
        if self.task == "workload":
            return f"hinss2021:sub-{self.subject}:ses-{self.session}"
        return f"gameemo:S{self.subject:02d}:{self.segment}"

    @property
    def true_label(self) -> str:
        if self.task == "workload":
            return HINSS_LABELS[HINSS_SEGMENTS[self.segment]]
        return GAMEEMO_LABELS[GAMEEMO_GAMES[self.segment]]

    def describe(self) -> str:
        if self.task == "workload":
            return f"sub-{self.subject} ses-{self.session} MATB {self.segment}"
        return f"S{self.subject:02d} {self.segment} ({CFG['gameemo']['games'][self.segment]})"


@dataclass
class Scenario:
    scenario_id: str
    name: str
    description: str
    duration_s: float
    interval_s: float
    predictor: str                 # "model" (trained fold models) or "stub" (true label + noise)
    tracks: list[Track]
    expected_actions: list[dict] = field(default_factory=list)
    confidence_gate: float | None = None   # overrides the policy gate (score-type models need a lower one)

    def tracks_for(self, task: str) -> list[Track]:
        return sorted((t for t in self.tracks if t.task == task), key=lambda t: t.scenario_start_s)

    def active_track(self, task: str, t: float) -> tuple[int, Track] | tuple[None, None]:
        """Index (within tracks_for(task)) and track playing at scenario time t."""
        found: tuple[int, Track] | tuple[None, None] = (None, None)
        for i, tr in enumerate(self.tracks_for(task)):
            if tr.scenario_start_s <= t + 1e-9:
                found = (i, tr)
        return found


def load_scenarios() -> dict[str, Scenario]:
    out = {}
    for path in sorted(SCENARIO_DIR.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        tracks = [Track(**t) for t in raw.pop("tracks")]
        for t in tracks:
            valid = HINSS_SEGMENTS if t.task == "workload" else GAMEEMO_GAMES
            if t.segment not in valid:
                raise ValueError(f"{path.name}: unknown {t.task} segment {t.segment!r}")
        sc = Scenario(tracks=tracks, **{k: v for k, v in raw.items() if not k.startswith("_")})
        out[sc.scenario_id] = sc
    return out


# ---------------------------------------------------------------- windows
@dataclass
class Window:
    X: np.ndarray | None           # (channels, times) or None when rejected / out of range
    ch_names: list[str]
    status: str                    # ok | rejected | out_of_range
    source_start_s: float
    window_id: str


@lru_cache(maxsize=16)
def _segment_windows(task: str, subject: int, session: int, segment: str, sfreq: int):
    """All cached windows of one continuous segment, keyed by start time (ms)."""
    if task == "workload":
        path = CFG["cache_dir"] / "hinss" / f"sub-{subject:02d}_ses-{session}_{sfreq}hz.npz"
    else:
        path = CFG["cache_dir"] / "gameemo" / f"sub-{subject:02d}.npz"
    if not path.exists():
        raise FileNotFoundError(f"cache file missing: {path} (run scripts/preprocess.py)")
    d = np.load(path)
    mask = d["condition"] == HINSS_SEGMENTS[segment] if task == "workload" else d["game"] == GAMEEMO_GAMES[segment]
    X, start, order = d["X"][mask], d["start_s"][mask], d["order"][mask]
    by_start = {int(round(s * 1000)): i for i, s in enumerate(start)}
    window_s = CFG["window"]["length_s"]
    # The segment spans every window position up to the last one, rejected or not.
    n_positions = int(order.max()) + 1 if len(order) else 0
    return X, list(d["ch_names"]), by_start, order, n_positions * CFG["window"]["hop_s"] + window_s - CFG["window"]["hop_s"]


def window_at(track: Track, source_s: float, sfreq: int) -> Window:
    X, ch, by_start, order, seg_len = _segment_windows(track.task, track.subject, track.session, track.segment, sfreq)
    hop = CFG["window"]["hop_s"]
    pos = int(round(source_s / hop))
    snapped = pos * hop
    wid = f"{track.recording_id}:{track.segment}:w{pos:05d}" if track.task == "workload" else f"{track.recording_id}:w{pos:05d}"
    if snapped < 0 or snapped + CFG["window"]["length_s"] > seg_len + 1e-6:
        return Window(None, ch, "out_of_range", snapped, wid)
    i = by_start.get(int(round(snapped * 1000)))
    if i is None:
        return Window(None, ch, "rejected", snapped, wid)
    return Window(X[i], ch, "ok", snapped, wid)
