"""Classical models.

* ``bp_lr`` and ``ts_lr`` train their logistic regression by epochs
  (``models/incremental.py``) and write 25/50/75% checkpoints.
* ``dummy``, ``bp_lda``, ``bp_rf``, ``bp_svm`` and ``mdm`` are single-call fits with no
  training progression to checkpoint. Each fold's fitted model is saved once to
  model_weights/<run>/fold_XX/<Model>_final.joblib.
* ``GroupCalibrated`` adds probability calibration (Platt/sigmoid) fitted on
  out-of-fold predictions where the folds are groups of TRAINING subjects, so no
  test-subject data and no same-subject window ever calibrates its own prediction.
  ``bp_svm`` always uses it (an SVM has no probabilities of its own); ``--calibrate``
  adds it to bp_lda, bp_rf and mdm.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..config import CFG
from ..transforms import ChannelScaler, CovChannelScaler, Flatten
from .incremental import CheckpointedPipeline, EpochLogReg

T = CFG["tuning"]

# File-name prefix per model: <name>_checkpoint_<p>%.<ext> and <name>_final.<ext>
MODEL_NAMES = {"dummy": "Dummy", "bp_lr": "BandPowerLR", "bp_lda": "BandPowerLDA",
               "bp_rf": "BandPowerRF", "bp_svm": "BandPowerSVM",
               "ts_lr": "TangentSpaceLR", "mdm": "MDM", "eegnet": "EEGNet", "shallow": "ShallowNet"}


class GroupCalibrated(BaseEstimator, ClassifierMixin):
    """Sigmoid calibration on out-of-fold decision scores, folds = groups.

    ``groups`` are subjects under LOSO. When the training set has a single subject
    (per-subject cross-session models) the harness passes contiguous time chunks
    instead, so neighbouring (correlated) windows never sit on both sides of a split.
    The final base model is refitted on all training windows (ensemble=False)."""

    def __init__(self, base, inner_folds: int = CFG["calibration"]["inner_folds"]):
        self.base = base
        self.inner_folds = inner_folds

    def fit(self, X, y, groups=None):
        if groups is None or len(np.unique(groups)) < 2:
            raise ValueError("GroupCalibrated needs at least 2 groups of training windows")
        n = min(self.inner_folds, len(np.unique(groups)))
        splits = list(GroupKFold(n_splits=n).split(X, y, groups))
        self.cal_ = CalibratedClassifierCV(clone(self.base), method="sigmoid", cv=splits,
                                           ensemble=False).fit(X, y)
        self.classes_ = self.cal_.classes_
        return self

    def predict_proba(self, X):
        return self.cal_.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def _cov_front(input_kind: str, channel_scale: bool) -> list:
    """Steps before the Riemannian classifier. Input is raw windows ('raw') or
    precomputed OAS covariances ('cov', or 'cov_aligned' after re-centering)."""
    from pyriemann.estimation import Covariances

    if input_kind == "raw":
        front = [("chscale", ChannelScaler())] if channel_scale else []
        return front + [("cov", Covariances(estimator="oas"))]
    return [("chscale", CovChannelScaler())] if channel_scale else []


def make_dummy(**_):
    return Pipeline([("flat", Flatten()), ("clf", DummyClassifier(strategy="most_frequent"))])


def make_bp_lr(tune: bool = False, fold_dir=None, meta=None, **_):
    """Input: band-power feature matrix (n, n_features)."""
    pipe = Pipeline([("scale", StandardScaler()), ("clf", EpochLogReg(C=T["default_C"]))])
    return CheckpointedPipeline(pipe, MODEL_NAMES["bp_lr"], tune=tune, fold_dir=fold_dir, meta=meta)


def make_bp_lda(calibrate: bool = False, **_):
    pipe = Pipeline([("scale", StandardScaler()),
                     ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])
    return GroupCalibrated(pipe) if calibrate else pipe


def make_bp_rf(calibrate: bool = False, seed: int = CFG["seed"], **_):
    """Random forest on band power. Trees are scale-free, so no scaler."""
    R = CFG["random_forest"]
    rf = RandomForestClassifier(n_estimators=R["n_estimators"], min_samples_leaf=R["min_samples_leaf"],
                                max_features=R["max_features"], class_weight="balanced_subsample",
                                n_jobs=R["n_jobs"], random_state=seed)
    return GroupCalibrated(rf) if calibrate else rf


def make_bp_svm(seed: int = CFG["seed"], **_):
    """RBF SVM on standardized band power; probabilities via grouped Platt scaling."""
    S = CFG["svm"]
    pipe = Pipeline([("scale", StandardScaler()),
                     ("clf", SVC(kernel="rbf", C=S["C"], gamma=S["gamma"], class_weight="balanced",
                                 random_state=seed))])
    return GroupCalibrated(pipe)


def make_ts_lr(tune: bool = False, input_kind: str = "raw", channel_scale: bool = True,
               fold_dir=None, meta=None, **_):
    """Tangent space + logistic regression. ``input_kind='cov'`` when covariances
    were precomputed (the harness always precomputes them); otherwise raw windows go in."""
    from pyriemann.tangentspace import TangentSpace

    steps = _cov_front(input_kind, channel_scale)
    steps += [("ts", TangentSpace(metric="riemann")), ("scale", StandardScaler()),
              ("clf", EpochLogReg(C=T["default_C"]))]
    return CheckpointedPipeline(Pipeline(steps), MODEL_NAMES["ts_lr"], tune=tune,
                                fold_dir=fold_dir, meta=meta)


def make_mdm(input_kind: str = "raw", channel_scale: bool = True, calibrate: bool = False, **_):
    from pyriemann.classification import MDM

    steps = _cov_front(input_kind, channel_scale)
    steps.append(("clf", MDM(metric="riemann")))
    pipe = Pipeline(steps)
    return GroupCalibrated(pipe) if calibrate else pipe
