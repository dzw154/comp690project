"""Classical models.

* ``bp_lr`` and ``ts_lr`` train their logistic regression by epochs
  (``models/incremental.py``) and write 25/50/75% checkpoints.
* ``dummy``, ``bp_lda`` and ``mdm`` are closed-form, single-call fits with no
  training progression to checkpoint. Each fold's fitted model is saved once to
  model_weights/<run>/fold_XX/<Model>_final.joblib.
"""
from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import CFG
from ..transforms import ChannelScaler, CovChannelScaler, Flatten
from .incremental import CheckpointedPipeline, EpochLogReg

T = CFG["tuning"]

# File-name prefix per model: <name>_checkpoint_<p>%.<ext> and <name>_final.<ext>
MODEL_NAMES = {"dummy": "Dummy", "bp_lr": "BandPowerLR", "bp_lda": "BandPowerLDA",
               "ts_lr": "TangentSpaceLR", "mdm": "MDM", "eegnet": "EEGNet"}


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


def make_bp_lda(**_):
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])


def make_ts_lr(tune: bool = False, input_kind: str = "raw", channel_scale: bool = True,
               fold_dir=None, meta=None, **_):
    """Tangent space + logistic regression. ``input_kind='cov'`` when covariances
    were precomputed (re-centering variant); otherwise raw windows go in."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    steps = _cov_front(input_kind, channel_scale)
    steps += [("ts", TangentSpace(metric="riemann")), ("scale", StandardScaler()),
              ("clf", EpochLogReg(C=T["default_C"]))]
    return CheckpointedPipeline(Pipeline(steps), MODEL_NAMES["ts_lr"], tune=tune,
                                fold_dir=fold_dir, meta=meta)


def make_mdm(input_kind: str = "raw", channel_scale: bool = True, **_):
    from pyriemann.classification import MDM
    from pyriemann.estimation import Covariances

    steps = _cov_front(input_kind, channel_scale)
    steps.append(("clf", MDM(metric="riemann")))
    return Pipeline(steps)
