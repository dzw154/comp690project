"""Evaluation harness (step 3 of the plan).

``run(cfg)`` fits one estimator per fold, writes results/<run_name>.json after
every fold (so an interrupted run resumes at the next unfinished fold), and
saves each fold's fitted model under model_weights/<run_name>/fold_XX/.

Stale-output guard: every run has a fingerprint of its settings (run options +
relevant config.yaml sections). It is stored in the results JSON and in
model_weights/<run_name>/fingerprint.json. If the settings changed since those
files were written, the run stops instead of silently resuming from them; pass
--fresh to discard that run's old results and weights.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np

from .config import CFG, set_seed
from .metrics import fold_metrics, proba_metrics, recording_level, summarize
from .models.classical import MODEL_NAMES
from .pipeline import (DEEP, ITERATIVE, RunConfig, build_inputs, calibration_units, high_class,
                       load_data, make_estimator, make_folds)

CHUNK_WINDOWS = 30  # 60 s of contiguous windows = one calibration group when only one subject trains


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def training_groups(data, mask: np.ndarray) -> np.ndarray:
    """Groups for inner splits (C search, calibration, early stopping): subjects when the
    training set has several, else contiguous 60 s chunks of each recording, so
    neighbouring windows never land on both sides of an inner split."""
    subj = data.subject[mask]
    if len(np.unique(subj)) > 1:
        return subj
    rec = data.recording[mask]
    chunk = data.order[mask] // CHUNK_WINDOWS
    _, ids = np.unique(np.char.add(np.char.add(rec.astype(str), "#"), chunk.astype(str)), return_inverse=True)
    return ids


def _fit(est, Z, y, groups, protect_group=None):
    from .models.classical import GroupCalibrated
    from .models.incremental import CheckpointedPipeline

    if isinstance(est, CheckpointedPipeline):  # bp_lr, ts_lr (C tuned inside by subject)
        est.fit(Z, y, groups=groups)
    elif isinstance(est, GroupCalibrated):
        est.fit(Z, y, groups=groups)
    elif hasattr(est, "max_epochs") and hasattr(est, "arch"):  # EEGNet / ShallowNet
        est.fit(Z, y, groups=groups, protect_group=protect_group)
    else:
        est.fit(Z, y)
    return est


def _check_fingerprint(cfg: RunConfig, out_path: Path, weights: Path, fresh: bool) -> None:
    fp = cfg.fingerprint()
    fp_file = weights / "fingerprint.json"
    if fresh:
        if weights.exists():
            shutil.rmtree(weights)
        out_path.unlink(missing_ok=True)
    stale = []
    if fp_file.exists() and json.loads(fp_file.read_text()).get("fingerprint") != fp:
        stale.append(str(weights))
    elif weights.exists() and any(weights.iterdir()) and not fp_file.exists():
        stale.append(f"{weights} (written before fingerprints existed)")
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        if prev.get("fingerprint") != fp:
            stale.append(str(out_path))
    if stale:
        raise RuntimeError("settings changed since these outputs were written:\n  " + "\n  ".join(stale)
                           + "\nRe-run with --fresh to discard them (or use a --tag to keep both).")
    weights.mkdir(parents=True, exist_ok=True)
    fp_file.write_text(json.dumps({"fingerprint": fp, "run": cfg.to_dict()}, indent=1))


def run(cfg: RunConfig, save_models: bool = True, fresh: bool = False, verbose: bool = True) -> dict:
    cfg.validate()
    set_seed(cfg.seed)
    t_start = time.time()
    out_path = CFG["results_dir"] / f"{cfg.name}.json"
    weights = CFG["weights_dir"] / cfg.name
    _check_fingerprint(cfg, out_path, weights, fresh)
    data = load_data(cfg)
    Z, kind = build_inputs(cfg, data)
    folds = make_folds(cfg, data)
    n_classes = len(data.class_names)
    hi = high_class(data)

    done: dict[str, dict] = {}
    if out_path.exists():
        done = {f["id"]: f for f in json.loads(out_path.read_text()).get("folds", [])}
    if verbose:
        print(f"[{cfg.name}] {data.summary()}; input {kind} {Z.shape}; {len(folds)} folds"
              + (f", {len(done)} already done" if done else ""), flush=True)

    fold_results = []
    for k, fold in enumerate(folds):
        if fold["id"] in done:
            fold_results.append(done[fold["id"]])
            continue
        set_seed(cfg.seed)
        t0 = time.time()
        fold_dir = weights / f"fold_{fold['id']}"
        est = make_estimator(cfg, kind, n_classes, fold_dir=fold_dir if save_models else None, fold=fold)
        if getattr(est, "meta", None) is not None:  # stored inside every checkpoint
            est.meta.update(ch_names=data.ch_names, sfreq=data.sfreq, class_names=data.class_names,
                            input_kind=kind, task=cfg.task)
        tr, te = fold["train"], fold["test"]
        groups = data.subject[tr] if cfg.model in DEEP else training_groups(data, tr)
        protect = fold["test_subject"] if cfg.scheme == "cross_session" else None
        _fit(est, Z[tr], data.y[tr], groups, protect)
        fit_s = time.time() - t0

        t1 = time.time()
        proba = est.predict_proba(Z[te])
        infer_ms = 1000 * (time.time() - t1) / max(te.sum(), 1)
        y_pred = proba.argmax(1)
        m = fold_metrics(data.y[te], y_pred, n_classes)
        m.update(proba_metrics(data.y[te], proba, n_classes, high_class=hi))
        fr = {
            "id": fold["id"], "test_subject": fold["test_subject"], "test_session": fold["test_session"],
            "n_train": int(tr.sum()), "n_test": int(te.sum()), "fit_seconds": fit_s,
            "inference_ms_per_window": infer_ms, "metrics": m,
            "y_true": data.y[te].tolist(), "y_pred": y_pred.tolist(),
            "proba": np.round(proba, 4).tolist(), "recording": data.recording[te].tolist(),
            "order": data.order[te].tolist(),
        }
        best = getattr(est, "best_params_", None)
        if best:
            fr["best_params"] = best
        if cfg.model in DEEP:
            fr["best_epoch"] = getattr(est, "best_epoch_", None)
            fr["epochs_run"] = len(getattr(est, "history_", []))
            fr["temperature"] = getattr(est, "temperature_", 1.0)
        if save_models and cfg.model not in ITERATIVE:
            fold_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"estimator": est, "run": cfg.to_dict(), "input_kind": kind,
                         "fingerprint": cfg.fingerprint(),
                         "fold": {k2: fold[k2] for k2 in ("id", "test_subject", "test_session")},
                         "ch_names": data.ch_names, "sfreq": data.sfreq, "task": cfg.task,
                         "class_names": data.class_names}, fold_dir / f"{MODEL_NAMES[cfg.model]}_final.joblib")
        fold_results.append(fr)
        if verbose:
            print(f"  fold {k + 1}/{len(folds)} {fold['id']}: bal_acc {m['balanced_accuracy']:.3f} "
                  f"f1 {m['f1_macro']:.3f} ece {m['ece']:.3f} (fit {fit_s:.1f}s, {infer_ms:.3f} ms/window)",
                  flush=True)
        _write(out_path, cfg, data, kind, fold_results, n_classes, complete=False, t_start=t_start)

    res = _write(out_path, cfg, data, kind, fold_results, n_classes,
                 complete=len(fold_results) == len(folds) and not cfg.max_folds, t_start=t_start)
    if verbose:
        s = res["summary"]
        print(f"[{cfg.name}] balanced accuracy {s['balanced_accuracy']['mean']:.3f} "
              f"+/- {s['balanced_accuracy']['std']:.3f} (worst {s['balanced_accuracy']['worst']:.3f}), "
              f"macro F1 {s['f1_macro']['mean']:.3f} +/- {s['f1_macro']['std']:.3f}, "
              f"ECE {s['ece']['mean']:.3f} -> {out_path}", flush=True)
    return res


def _write(path: Path, cfg, data, kind, folds, n_classes, complete, t_start) -> dict:
    res = {
        "run_name": cfg.name, "config": cfg.to_dict(), "fingerprint": cfg.fingerprint(),
        "complete": complete, "dataset": data.dataset, "task": cfg.task,
        "class_names": data.class_names, "input_kind": kind,
        "chance": 1.0 / n_classes, "high_class": high_class(data),
        "n_subjects": int(len(np.unique(data.subject))),
        "class_support": np.bincount(data.y, minlength=n_classes).tolist(),
        "calibration_assumption": cfg.scaling == "subject-calibrated" or cfg.align,
        "elapsed_seconds": time.time() - t_start,
        "summary": summarize(folds) if folds else None,
        "folds": folds,
    }
    if data.dataset == "gameemo" and folds:
        res["recording_level"] = recording_level(folds, n_classes)
    path.write_text(json.dumps(res, default=_json_default))
    return res


def permute_recording_labels(data, rng: np.random.RandomState) -> np.ndarray:
    """Shuffle labels at the level they were assigned: whole recordings (one MATB
    block / one game). Within each calibration unit (subject-session) the recordings
    swap labels, so every window of a recording keeps one label, class balance is
    kept, and block-level drift stays as exploitable as in the real labels. Shuffling
    single windows instead destroys that structure and gives a null that is too easy
    (chance threshold too low, significance overstated)."""
    y = data.y.copy()
    units = calibration_units(data)
    for u in np.unique(units):
        m = units == u
        recs = np.unique(data.recording[m])
        labels = np.array([data.y[m & (data.recording == r)][0] for r in recs])
        for r, lab in zip(recs, labels[rng.permutation(len(recs))]):
            y[m & (data.recording == r)] = lab
    return y


def permutation_test(cfg: RunConfig, n_permutations: int = 100, observed: float | None = None,
                     verbose: bool = True) -> dict:
    """Label-shuffle test: recording labels are permuted within each subject-session,
    the full fold loop is re-run, and the mean balanced accuracy is recorded. The 95th
    percentile is the empirical chance threshold. Meant for the fast classical models."""
    cfg.validate()
    data = load_data(cfg)
    Z, kind = build_inputs(cfg, data)
    folds = make_folds(cfg, data)
    n_classes = len(data.class_names)
    rng = np.random.RandomState(cfg.seed)
    scores = []
    for p in range(n_permutations):
        y = permute_recording_labels(data, rng)
        fold_scores = []
        for fold in folds:
            est = make_estimator(cfg, kind, n_classes)
            if hasattr(est, "verbose"):
                est.verbose = False
            tr, te = fold["train"], fold["test"]
            if len(np.unique(y[tr])) < n_classes:  # possible for tiny smoke-test subsets
                continue
            _fit(est, Z[tr], y[tr], training_groups(data, tr), fold["test_subject"]
                 if cfg.scheme == "cross_session" else None)
            fold_scores.append(fold_metrics(y[te], est.predict(Z[te]), n_classes)["balanced_accuracy"])
        scores.append(float(np.mean(fold_scores)))
        if verbose:
            print(f"  permutation {p + 1}/{n_permutations}: {scores[-1]:.3f}", flush=True)
    scores = np.array(scores)
    out = {"n_permutations": n_permutations, "scheme": "recording-level within subject-session",
           "scores": scores.tolist(), "threshold_95": float(np.percentile(scores, 95))}
    if observed is not None:
        out["observed"] = observed
        out["p_value"] = float((1 + (scores >= observed).sum()) / (n_permutations + 1))
    return out
