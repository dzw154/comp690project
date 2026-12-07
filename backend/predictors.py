"""Model inference for replay: one predictor per scenario track.

"model" predictors wrap src.inference.StatePredictor around a saved LOSO fold model.
Demo rule (src/inference.py): subject X is scored only by the model of fold X, which
never saw X during training, so replay shows held-out performance.

"stub" predictors read the track's true label and add seeded noise (Data Model Contract,
"Model output rules"). They exercise every policy branch without claiming accuracy.
A model predictor falls back to a stub when its fold model is missing; the
model_version says so ("stub-0").
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.config import CFG

from . import settings
from .replay import HINSS_LABELS, Track

CLASSES = {"workload": HINSS_LABELS, "emotion": ["negative", "positive"]}   # stub predictors
# Contract label sets a trained model may produce, per runtime task (contract v0.3).
MODEL_CLASSES = {"workload": [HINSS_LABELS, ["not_high", "high"]], "emotion": [["negative", "positive"]]}
# Runtime task -> (dataset, model tasks in order of preference)
_RUN_TASKS = {"workload": ("hinss", [settings.WORKLOAD_TASK] + [t for t in ("workload_high", "workload")
                                                                  if t != settings.WORKLOAD_TASK]),
              "emotion": ("gameemo", ["valence"])}
_CALIBRATED = {"bp_svm"}   # Platt-scaled inside training subjects


class Predictor:
    task: str
    classes: list[str]
    model_version: str
    preprocessing_version: str
    confidence_type: str
    sfreq: int
    note: str = ""

    def reset(self) -> None: ...

    def predict(self, X: np.ndarray, ch_names: list[str], track: Track) -> list[float]:
        raise NotImplementedError


class StubPredictor(Predictor):
    def __init__(self, task: str, seed: int, note: str = ""):
        self.task, self.classes = task, CLASSES[task]
        self.model_version, self.confidence_type = "stub-0", "calibrated_probability"
        self.preprocessing_version = "hinss-prep-0.1" if task == "workload" else "gameemo-prep-0.1"
        self.sfreq = int(CFG["hinss"]["sfreq"] if task == "workload" else CFG["gameemo"]["sfreq"])
        self.rng = np.random.default_rng(seed)
        self.note = note

    def predict(self, X, ch_names, track):
        conf = float(np.clip(self.rng.normal(0.82, 0.06), 0.5, 0.97))
        if self.rng.random() < 0.06:        # occasional low-confidence window
            conf = float(self.rng.uniform(0.45, 0.65))
        k = self.classes.index(track.true_label)
        rest = (1 - conf) / (len(self.classes) - 1)
        return [conf if i == k else rest for i in range(len(self.classes))]


class ModelPredictor(Predictor):
    def __init__(self, task: str, run: dict, path: Path, alpha: float):
        from src.inference import StatePredictor

        self.task = task
        self.sp = StatePredictor(path, alpha=alpha, threshold=0.0)
        contract = CFG["contract_labels"].get(self.sp.task, {})
        self.model_classes = [contract.get(n, n) for n in self.sp.class_names]
        allowed = [c for c in MODEL_CLASSES[task] if sorted(c) == sorted(self.model_classes)]
        if not allowed:
            raise ValueError(f"{path}: classes {self.model_classes} do not map onto {MODEL_CLASSES[task]}")
        self.classes = allowed[0]          # contract order, e.g. ["not_high", "high"]
        self.sfreq = int(self.sp.sfreq)
        self.model_version = f"{run['run_name']}@fold_{self.sp.fold['id'] if self.sp.fold else '?'}"
        self.preprocessing_version = f"{run['dataset']}-prep-{run['fingerprint']}"
        calibrated = run["config"].get("calibrate") or run["config"]["model"] in _CALIBRATED
        self.confidence_type = "calibrated_probability" if calibrated else "score"

    def reset(self):
        self.sp.reset()

    def predict(self, X, ch_names, track):
        out = self.sp.update(X, ch_names)["smoothed"]
        by_name = dict(zip(self.model_classes, out))
        return [float(by_name[c]) for c in self.classes]


# ---------------------------------------------------------------- run selection
@lru_cache(maxsize=1)
def available_runs() -> dict[str, list[dict]]:
    """Complete, replayable runs per task: preferred model task first (see
    settings.WORKLOAD_TASK), then best LOSO balanced accuracy."""
    out: dict[str, list[dict]] = {"workload": [], "emotion": []}
    for path in Path(CFG["results_dir"]).glob("*.json"):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        cfg = d.get("config") or {}
        for task, (dataset, run_tasks) in _RUN_TASKS.items():
            if (d.get("dataset") != dataset or d.get("task") not in run_tasks or not d.get("complete")
                    or cfg.get("scheme") != "loso" or cfg.get("model") == "dummy"
                    or cfg.get("scaling") != "train-only" or cfg.get("align")):
                continue
            wdir = Path(CFG["weights_dir"]) / d["run_name"]
            if not wdir.is_dir():
                continue
            out[task].append({"run_name": d["run_name"], "dataset": dataset, "config": cfg,
                              "model_task": d["task"], "task_rank": run_tasks.index(d["task"]),
                              "fingerprint": d.get("fingerprint", ""), "weights_dir": str(wdir),
                              "balanced_accuracy": d["summary"]["balanced_accuracy"]["mean"],
                              "folds": {f["id"]: f["metrics"]["balanced_accuracy"] for f in d.get("folds", [])}})
    for runs in out.values():
        runs.sort(key=lambda r: (r["task_rank"], -r["balanced_accuracy"]))
    return out


def chosen_run(task: str) -> dict | None:
    runs = available_runs()[task]
    forced = settings.WORKLOAD_RUN if task == "workload" else settings.EMOTION_RUN
    if forced:
        match = [r for r in runs if r["run_name"] == forced]
        if not match:
            raise ValueError(f"forced run {forced!r} is not a complete LOSO run with saved models")
        return match[0]
    return runs[0] if runs else None


def fold_model_path(run: dict, subject: int) -> Path | None:
    files = sorted(Path(run["weights_dir"], f"fold_S{subject:02d}").glob("*_final.*"))
    return files[0] if files else None


def make_predictor(task: str, track: Track, mode: str, seed: int) -> Predictor:
    if mode == "stub":
        return StubPredictor(task, seed, note="stub predictor (true label + noise)")
    run = chosen_run(task)
    if run is None:
        return StubPredictor(task, seed, note="no trained model found, using stub")
    path = fold_model_path(run, track.subject)
    if path is None:
        return StubPredictor(task, seed, note=f"{run['run_name']} has no fold model for this subject, using stub")
    p = ModelPredictor(task, run, path, settings.SMOOTHING_ALPHA)
    fold_acc = run["folds"].get(f"S{track.subject:02d}")
    p.note = (f"{run['config']['model']} fold S{track.subject:02d} (trained without this subject"
              + (f", held-out balanced accuracy {fold_acc:.2f})" if fold_acc is not None else ")"))
    return p


def status() -> dict:
    out = {}
    for task in ("workload", "emotion"):
        run = chosen_run(task)
        out[task] = ({"run": run["run_name"], "model_task": run["model_task"],
                      "loso_balanced_accuracy": round(run["balanced_accuracy"], 3)}
                     if run else {"run": None, "fallback": "stub-0"})
    return out
