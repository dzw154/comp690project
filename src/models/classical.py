"""Classical (non-iterative, single-fit) models.

Every estimator here is fitted in one call and cannot be paused and resumed in a
meaningful way, so training checkpoints do not apply. Each fold's fitted model is
saved once, after fitting, to model_weights/<run>/fold_XX/model.joblib.
"""
from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import CFG
from ..transforms import ChannelScaler, Flatten

T = CFG["tuning"]


def _lr():
    return LogisticRegression(C=T["default_C"], max_iter=5000)


def _tuned(pipe: Pipeline, tune: bool):
    if not tune:
        return pipe
    return GridSearchCV(pipe, {"clf__C": T["C_grid"]}, cv=GroupKFold(n_splits=T["inner_folds"]),
                        scoring="balanced_accuracy", n_jobs=-1)


def make_dummy(**_):
    return Pipeline([("flat", Flatten()), ("clf", DummyClassifier(strategy="most_frequent"))])


def make_bp_lr(tune: bool = False, **_):
    """Input: band-power feature matrix (n, n_features)."""
    return _tuned(Pipeline([("scale", StandardScaler()), ("clf", _lr())]), tune)


def make_bp_lda(**_):
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])


def make_ts_lr(tune: bool = False, input_kind: str = "raw", channel_scale: bool = True, **_):
    """Tangent space + logistic regression. ``input_kind='cov'`` when covariances
    were precomputed (re-centering variant); otherwise raw windows go in."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    steps = []
    if input_kind == "raw":
        if channel_scale:
            steps.append(("chscale", ChannelScaler()))
        steps.append(("cov", Covariances(estimator="oas")))
    steps += [("ts", TangentSpace(metric="riemann")), ("scale", StandardScaler()), ("clf", _lr())]
    return _tuned(Pipeline(steps), tune)


def make_mdm(input_kind: str = "raw", channel_scale: bool = True, **_):
    from pyriemann.classification import MDM
    from pyriemann.estimation import Covariances

    steps = []
    if input_kind == "raw":
        if channel_scale:
            steps.append(("chscale", ChannelScaler()))
        steps.append(("cov", Covariances(estimator="oas")))
    steps.append(("clf", MDM(metric="riemann")))
    return Pipeline(steps)
