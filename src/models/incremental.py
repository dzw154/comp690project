"""Epoch-trained logistic regression with 25/50/75% checkpoints.

scikit-learn's ``LogisticRegression`` (lbfgs) fits in one call, so it cannot be
paused and resumed. To give the band-power and tangent-space models resumable
checkpoints, the classifier is trained by epochs instead:

    preprocessing (scaler / covariances / tangent space) ── fitted once on the training fold
    classifier: SGDClassifier(loss="log_loss", L2), one partial_fit pass per epoch
                over a freshly shuffled order of the training windows
    after epoch 25%, 50%, 75% of max_epochs ──► <Model>_checkpoint_<p>%.joblib
    after the last epoch                     ──► <Model>_final.joblib

The L2 strength matches LogisticRegression: alpha = 1 / (C * n_train). Each
checkpoint pickles the whole fitted pipeline (preprocessing + partially trained
classifier, including its step counter and learning-rate state), the epoch, and
the shuffle RNG state, so resuming reproduces an uninterrupted run exactly. It also
stores the run config and fold, so any checkpoint can be evaluated on its own.

Checkpoint files are written and read by this project only (joblib = pickle).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

from .. import checkpoint as ck
from ..config import CFG

L = CFG["linear_sgd"]


class EpochLogReg(BaseEstimator, ClassifierMixin):
    """L2 logistic regression trained by SGD epochs (no checkpoints on its own)."""

    def __init__(self, C: float = 1.0, max_epochs: int = L["max_epochs"], seed: int = CFG["seed"]):
        self.C = C
        self.max_epochs = max_epochs
        self.seed = seed

    def init(self, X, y):
        self.classes_ = np.unique(y)
        # "balanced" class weights, computed once (partial_fit cannot take the string):
        # Hinss workload_high is 2:1 and GAMEEMO loses windows unevenly to rejection.
        counts = np.bincount(np.searchsorted(self.classes_, y))
        weights = {c: len(y) / (len(self.classes_) * n) for c, n in zip(self.classes_, counts)}
        self.clf_ = SGDClassifier(loss="log_loss", penalty="l2", alpha=1.0 / (self.C * len(y)),
                                  learning_rate="optimal", shuffle=False, random_state=self.seed,
                                  class_weight=weights)
        self.rng_ = np.random.RandomState(self.seed)
        self.epoch_ = 0
        return self

    def step(self, X, y):
        order = self.rng_.permutation(len(y))
        self.clf_.partial_fit(X[order], y[order], classes=self.classes_)
        self.epoch_ += 1

    def fit(self, X, y):
        self.init(X, y)
        for _ in range(self.max_epochs):
            self.step(X, y)
        return self

    def predict_proba(self, X):
        return self.clf_.predict_proba(X)

    def predict(self, X):
        return self.clf_.predict(X)


class CheckpointedPipeline(BaseEstimator, ClassifierMixin):
    """Fits ``pipeline`` (whose last step is an EpochLogReg) with checkpoints.

    If ``tune`` is set, C is chosen first by an inner GroupKFold over training
    subjects (no checkpoints during the search), then the chosen model is trained
    with checkpoints."""

    def __init__(self, pipeline: Pipeline, model_name: str, tune: bool = False,
                 fold_dir: str | None = None, meta: dict | None = None, verbose: bool = True):
        self.pipeline = pipeline
        self.model_name = model_name
        self.tune = tune
        self.fold_dir = fold_dir
        self.meta = meta
        self.verbose = verbose

    def _path(self, label: str) -> Path:
        return Path(self.fold_dir) / f"{self.model_name}_{label}.joblib"

    def _save(self, label: str, pipe: Pipeline, extra: dict | None = None) -> None:
        if not self.fold_dir:
            return
        clf = pipe.steps[-1][1]
        state = {"kind": "epoch_logreg", "model_name": self.model_name, "pipeline": pipe,
                 "epoch": clf.epoch_, "max_epochs": clf.max_epochs, "C": clf.C,
                 "rng": clf.rng_.get_state(), "meta": self.meta or {}}
        state.update(extra or {})
        path = self._path(label)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        joblib.dump(state, tmp)
        tmp.replace(path)

    def _search_C(self, pipe: Pipeline, X, y, groups) -> dict:
        """Inner GroupKFold by subject over the C grid. The preprocessing steps do
        not depend on C, so they are fitted once per inner split and shared by every
        C value (6x fewer tangent-space fits than a plain GridSearchCV). Candidate C
        values are scored with lbfgs logistic regression (same objective); only the
        chosen model is trained by SGD epochs with checkpoints."""
        from joblib import Parallel, delayed
        from sklearn.metrics import balanced_accuracy_score

        grid = CFG["tuning"]["C_grid"]
        n_splits = min(CFG["tuning"]["inner_folds"], len(np.unique(groups)))
        clf_name, clf_proto = pipe.steps[-1]

        def one_split(tr, va):
            pre = clone(pipe[:-1])
            try:
                Xtr = pre.fit_transform(X[tr], y[tr])
                Xva = pre.transform(X[va])
            except ValueError:  # e.g. a numerically non-PD covariance in this split
                return [np.nan] * len(grid)
            scores = []
            for C in grid:
                # Same objective as EpochLogReg (L2 log loss, balanced class weights,
                # alpha = 1/(C n)) solved in one lbfgs call: the search only has to rank
                # C values, and 100 SGD epochs per C x split made it ~20x slower.
                clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xtr, y[tr])
                scores.append(balanced_accuracy_score(y[va], clf.predict(Xva)))
            return scores

        splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
        res = Parallel(n_jobs=min(len(splits), CFG["tuning"].get("n_jobs", 4)))(
            delayed(one_split)(tr, va) for tr, va in splits)
        mean = np.nanmean(np.array(res, dtype=float), axis=0)
        best = grid[int(np.nanargmax(mean))]
        if self.verbose:
            print(f"  [{self.model_name}] C search {dict((c, round(float(m), 3)) for c, m in zip(grid, mean))} -> C={best}",
                  flush=True)
        return {f"{clf_name}__C": best}

    def fit(self, X, y, groups=None):
        final = self._path("final") if self.fold_dir else None
        if final is not None and final.exists():
            self.pipeline_ = joblib.load(final)["pipeline"]
            self.classes_ = self.pipeline_.steps[-1][1].classes_
            return self

        resume = None
        if self.fold_dir:
            ckpts = sorted(Path(self.fold_dir).glob(f"{self.model_name}_checkpoint_*%.joblib"),
                           key=lambda p: int(p.stem.rsplit("_", 1)[1].rstrip("%")))
            resume = ckpts[-1] if ckpts else None

        if resume is not None:
            st = joblib.load(resume)
            pipe, best_C = st["pipeline"], st["C"]
            self.best_params_ = st.get("best_params")
            clf = pipe.steps[-1][1]
            clf.rng_.set_state(st["rng"])
            if self.verbose:
                print(f"  [{self.model_name}] resumed from {resume.name} at epoch {clf.epoch_}", flush=True)
            Xt = pipe[:-1].transform(X)
        else:
            pipe = clone(self.pipeline)
            if self.tune and groups is not None:
                self.best_params_ = self._search_C(pipe, X, y, groups)
                pipe.set_params(**self.best_params_)
            else:
                self.best_params_ = None
            Xt = pipe[:-1].fit_transform(X, y)
            clf = pipe.steps[-1][1]
            clf.init(Xt, y)

        save_at = ck.checkpoint_epochs(clf.max_epochs, CFG["checkpoint_fractions"])
        while clf.epoch_ < clf.max_epochs:
            clf.step(Xt, y)
            if clf.epoch_ in save_at:
                pct = int(round(save_at[clf.epoch_] * 100))
                self._save(f"checkpoint_{pct}%", pipe, {"best_params": self.best_params_})
                if self.verbose:
                    print(f"  [{self.model_name}] {self.model_name}_checkpoint_{pct}% (epoch {clf.epoch_})",
                          flush=True)
        self._save("final", pipe, {"best_params": self.best_params_, "final": True})
        self.pipeline_ = pipe
        self.classes_ = clf.classes_
        return self

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X)

    def predict(self, X):
        return self.pipeline_.predict(X)
