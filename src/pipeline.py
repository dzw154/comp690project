"""Turns a run configuration into model inputs and per-fold estimators.

Dataflow for one run:

    cache .npz ──► EEGData (X, y, subject, session, ...)
        │  optional: 14-channel subset, 30 Hz low-pass (no-gamma ablation)
        ▼
    representation (non-learned, per window)
        bp_*      : band-power features  (n, n_features)
        ts_*/mdm  : raw windows (n, ch, t), or OAS covariances (n, ch, ch) when re-centering
        eegnet    : raw windows at 128 Hz (n, ch, 256)
        │  scaling = subject-calibrated → z-score per calibration unit (subject-session)
        │  align                       → re-centering (covariances) / Euclidean alignment (EEGNet)
        ▼
    folds (scheme) ──► make_estimator(fold) ──► fit on train ──► predict_proba on test
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .config import CFG
from .data import gameemo, hinss
from .data.common import EEGData
from .features import band_power_features, covariances
from .models import classical
from .transforms import lowpass, per_group_euclidean_align, per_group_recenter, per_group_zscore

MODELS = ["dummy", "bp_lr", "bp_lda", "ts_lr", "mdm", "eegnet"]
ITERATIVE = {"eegnet", "bp_lr", "ts_lr"}  # models with resumable 25/50/75% checkpoints
SCHEMES = ["cross_session", "loso"]
SCALINGS = ["train-only", "subject-calibrated"]


@dataclass
class RunConfig:
    dataset: str                       # hinss | gameemo
    model: str                         # one of MODELS
    scheme: str                        # cross_session | loso
    scaling: str = "train-only"        # train-only | subject-calibrated
    task: str = "workload"             # hinss: workload; gameemo: valence | game
    align: bool = False                # re-centering (Riemannian) / EA (EEGNet)
    channels14: bool = False           # Hinss: keep the 14 GAMEEMO channels
    no_gamma: bool = False             # GAMEEMO: drop 30-45 Hz
    subjects: list[int] | None = None  # restrict subjects (smoke tests)
    max_folds: int | None = None
    max_epochs: int | None = None      # override EEGNet max_epochs (smoke tests)
    tag: str = ""
    seed: int = CFG["seed"]
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        assert self.dataset in ("hinss", "gameemo")
        assert self.model in MODELS, f"model must be one of {MODELS}"
        assert self.scheme in SCHEMES and self.scaling in SCALINGS
        if self.dataset == "gameemo":
            assert self.scheme == "loso", "GAMEEMO has one session per subject: use loso"
            assert self.task in ("valence", "game")
        else:
            self.task = "workload"
        if self.align and self.model not in ("ts_lr", "mdm", "eegnet"):
            raise ValueError("--align applies to ts_lr, mdm and eegnet only")

    @property
    def name(self) -> str:
        ds = self.dataset if self.dataset == "hinss" else f"gameemo-{self.task}"
        model = self.model + ({"eegnet": "+ea"}.get(self.model, "+rc") if self.align else "")
        parts = [ds, model, self.scheme, self.scaling]
        if self.channels14:
            parts.append("14ch")
        if self.no_gamma:
            parts.append("nogamma")
        if self.tag:
            parts.append(self.tag)
        return "_".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


def load_data(cfg: RunConfig) -> EEGData:
    if cfg.dataset == "hinss":
        sfreq = CFG["hinss"]["sfreq_eegnet"] if cfg.model == "eegnet" else CFG["hinss"]["sfreq"]
        chans = CFG["hinss"]["channels_14"] if cfg.channels14 else None
        data = hinss.load(subjects=cfg.subjects, sfreq=sfreq, channels=chans)
    else:
        data = gameemo.load(subjects=cfg.subjects, target=cfg.task)
    return data


def calibration_units(data: EEGData) -> np.ndarray:
    """One calibration unit = one subject-session (GAMEEMO has one session)."""
    return data.subject * 10 + data.session


def build_inputs(cfg: RunConfig, data: EEGData) -> tuple[np.ndarray, str]:
    """Return (Z, input_kind) where input_kind is 'features', 'raw' or 'cov'."""
    X = data.X
    units = calibration_units(data)
    raw_model = cfg.model in ("ts_lr", "mdm", "eegnet")
    if cfg.no_gamma and raw_model:
        X = lowpass(X, data.sfreq, 30.0)

    if cfg.model in ("bp_lr", "bp_lda"):
        Z, _ = band_power_features(X, data.sfreq, data.ch_names, data.dataset, drop_gamma=cfg.no_gamma)
        if cfg.scaling == "subject-calibrated":
            Z = per_group_zscore(Z, units)
        return Z, "features"

    if cfg.model == "dummy":
        return X[:, :1, :1].reshape(len(X), 1), "features"

    if cfg.scaling == "subject-calibrated":
        X = per_group_zscore(X, units)
    if cfg.model in ("ts_lr", "mdm"):
        # Covariances are per-window and label-free, so they are computed once here
        # instead of inside every fold and every C-search split. This also keeps the
        # parallel C search small: (n, 61, 61) instead of (n, 61, 500) per worker.
        C = covariances(X)
        return (per_group_recenter(C, units), "cov_aligned") if cfg.align else (C, "cov")
    if cfg.align and cfg.model == "eegnet":
        X = per_group_euclidean_align(X, units)
    return X, "raw"


def make_folds(cfg: RunConfig, data: EEGData) -> list[dict]:
    """Each fold: dict(id, test_subject, test_session, train (bool mask), test (bool mask))."""
    folds = []
    subjects = np.unique(data.subject)
    if cfg.scheme == "loso":
        for s in subjects:
            test = data.subject == s
            folds.append(dict(id=f"S{s:02d}", test_subject=int(s), test_session=None,
                              train=~test, test=test))
    else:
        for s in subjects:
            for tr_ses, te_ses in ((1, 2), (2, 1)):
                test = (data.subject == s) & (data.session == te_ses)
                own = (data.subject == s) & (data.session == tr_ses)
                # EEGNet: other subjects (both sessions) + the target's other session.
                train = own | (data.subject != s) if cfg.model == "eegnet" else own
                folds.append(dict(id=f"S{s:02d}_ses{tr_ses}to{te_ses}", test_subject=int(s),
                                  test_session=te_ses, train=train, test=test))
    if cfg.max_folds:
        folds = folds[: cfg.max_folds]
    return folds


def make_estimator(cfg: RunConfig, input_kind: str, n_classes: int, fold_dir=None, fold=None):
    tune = cfg.scheme == "loso"
    chan_scale = cfg.scaling == "train-only" and input_kind != "cov_aligned"
    meta = {"run": cfg.to_dict(), "run_name": cfg.name,
            "fold": {k: fold[k] for k in ("id", "test_subject", "test_session")} if fold else None}
    fold_dir = str(fold_dir) if fold_dir else None
    if cfg.model == "dummy":
        return classical.make_dummy()
    if cfg.model == "bp_lr":
        return classical.make_bp_lr(tune=tune, fold_dir=fold_dir, meta=meta)
    if cfg.model == "bp_lda":
        return classical.make_bp_lda()
    if cfg.model == "ts_lr":
        return classical.make_ts_lr(tune=tune, input_kind=input_kind, channel_scale=chan_scale,
                                    fold_dir=fold_dir, meta=meta)
    if cfg.model == "mdm":
        return classical.make_mdm(input_kind=input_kind, channel_scale=chan_scale)
    if cfg.model == "eegnet":
        from .models.eegnet import EEGNetClassifier

        E = CFG["eegnet"]
        drop = E["dropout_loso"] if cfg.scheme == "loso" else E["dropout_cross_session"]
        return EEGNetClassifier(
            n_classes=n_classes, drop_prob=drop, max_epochs=cfg.max_epochs or E["max_epochs"],
            seed=cfg.seed, channel_scale=chan_scale, fold_dir=fold_dir, meta=meta)
    raise ValueError(cfg.model)
