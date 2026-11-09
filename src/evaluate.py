"""Evaluation harness (step 3 of the plan).

``run(cfg)`` fits one estimator per fold, writes results/<run_name>.json after
every fold (so an interrupted run resumes at the next unfinished fold), and
saves each fold's fitted model under model_weights/<run_name>/fold_XX/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np

from .config import CFG, set_seed
from .metrics import fold_metrics, recording_level, summarize
from .models.classical import MODEL_NAMES
from .pipeline import ITERATIVE, RunConfig, build_inputs, calibration_units, load_data, make_estimator, make_folds


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _fit(est, Z, y, groups, protect_group=None):
    from .models.incremental import CheckpointedPipeline

    if isinstance(est, CheckpointedPipeline):  # bp_lr, ts_lr (C tuned inside by subject)
        est.fit(Z, y, groups=groups)
    elif hasattr(est, "max_epochs"):  # EEGNet
        est.fit(Z, y, groups=groups, protect_group=protect_group)
    else:
        est.fit(Z, y)
    return est


def run(cfg: RunConfig, save_models: bool = True, fresh: bool = False, verbose: bool = True) -> dict:
    cfg.validate()
    set_seed(cfg.seed)
    t_start = time.time()
    data = load_data(cfg)
    Z, kind = build_inputs(cfg, data)
    folds = make_folds(cfg, data)
    n_classes = len(data.class_names)
    out_path = CFG["results_dir"] / f"{cfg.name}.json"
    weights = CFG["weights_dir"] / cfg.name

    done: dict[str, dict] = {}
    if out_path.exists() and not fresh:
        prev = json.loads(out_path.read_text())
        if prev.get("config", {}).get("subjects") == cfg.subjects:
            done = {f["id"]: f for f in prev.get("folds", [])}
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
                            input_kind=kind)
        tr, te = fold["train"], fold["test"]
        groups = data.subject[tr]
        protect = fold["test_subject"] if cfg.scheme == "cross_session" else None
        _fit(est, Z[tr], data.y[tr], groups, protect)
        fit_s = time.time() - t0

        t1 = time.time()
        proba = est.predict_proba(Z[te])
        infer_ms = 1000 * (time.time() - t1) / max(te.sum(), 1)
        y_pred = proba.argmax(1)
        m = fold_metrics(data.y[te], y_pred, n_classes)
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
        if cfg.model == "eegnet":
            fr["best_epoch"] = getattr(est, "best_epoch_", None)
            fr["epochs_run"] = len(getattr(est, "history_", []))
        if save_models and cfg.model not in ITERATIVE:
            fold_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"estimator": est, "run": cfg.to_dict(), "input_kind": kind,
                         "fold": {k2: fold[k2] for k2 in ("id", "test_subject", "test_session")},
                         "ch_names": data.ch_names, "sfreq": data.sfreq,
                         "class_names": data.class_names}, fold_dir / f"{MODEL_NAMES[cfg.model]}_final.joblib")
        fold_results.append(fr)
        if verbose:
            print(f"  fold {k + 1}/{len(folds)} {fold['id']}: bal_acc {m['balanced_accuracy']:.3f} "
                  f"f1 {m['f1_macro']:.3f} (fit {fit_s:.1f}s, {infer_ms:.3f} ms/window)", flush=True)
        _write(out_path, cfg, data, kind, fold_results, n_classes, complete=False, t_start=t_start)

    res = _write(out_path, cfg, data, kind, fold_results, n_classes, complete=True, t_start=t_start)
    if verbose:
        s = res["summary"]
        print(f"[{cfg.name}] balanced accuracy {s['balanced_accuracy']['mean']:.3f} "
              f"+/- {s['balanced_accuracy']['std']:.3f}, macro F1 {s['f1_macro']['mean']:.3f} "
              f"+/- {s['f1_macro']['std']:.3f} -> {out_path}", flush=True)
    return res


def _write(path: Path, cfg, data, kind, folds, n_classes, complete, t_start) -> dict:
    res = {
        "run_name": cfg.name, "config": cfg.to_dict(), "complete": complete,
        "dataset": data.dataset, "class_names": data.class_names, "input_kind": kind,
        "chance": 1.0 / n_classes,
        "calibration_assumption": cfg.scaling == "subject-calibrated" or cfg.align,
        "elapsed_seconds": time.time() - t_start,
        "summary": summarize(folds) if folds else None,
        "folds": folds,
    }
    if data.dataset == "gameemo" and folds:
        res["recording_level"] = recording_level(folds, n_classes)
    path.write_text(json.dumps(res, default=_json_default))
    return res


def permutation_test(cfg: RunConfig, n_permutations: int = 100, observed: float | None = None,
                     verbose: bool = True) -> dict:
    """Label-shuffle test: labels are permuted within each calibration unit (so
    every subject-session keeps its class balance), the full fold loop is re-run,
    and the mean balanced accuracy is recorded. The 95th percentile is the
    empirical chance threshold. Meant for the fast classical models."""
    cfg.validate()
    data = load_data(cfg)
    Z, kind = build_inputs(cfg, data)
    folds = make_folds(cfg, data)
    n_classes = len(data.class_names)
    units = calibration_units(data)
    rng = np.random.RandomState(cfg.seed)
    scores = []
    for p in range(n_permutations):
        y = data.y.copy()
        for u in np.unique(units):
            m = np.flatnonzero(units == u)
            y[m] = y[rng.permutation(m)]
        fold_scores = []
        for fold in folds:
            est = make_estimator(cfg, kind, n_classes)
            if hasattr(est, "verbose"):
                est.verbose = False
            tr, te = fold["train"], fold["test"]
            _fit(est, Z[tr], y[tr], data.subject[tr])
            fold_scores.append(fold_metrics(y[te], est.predict(Z[te]), n_classes)["balanced_accuracy"])
        scores.append(float(np.mean(fold_scores)))
        if verbose:
            print(f"  permutation {p + 1}/{n_permutations}: {scores[-1]:.3f}", flush=True)
    scores = np.array(scores)
    out = {"n_permutations": n_permutations, "scores": scores.tolist(),
           "threshold_95": float(np.percentile(scores, 95))}
    if observed is not None:
        out["observed"] = observed
        out["p_value"] = float((1 + (scores >= observed).sum()) / (n_permutations + 1))
    return out
