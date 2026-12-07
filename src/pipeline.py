"""Turns a run configuration into model inputs and per-fold estimators.

The two datasets never meet here: one run = one dataset, one task, one model.
Workload (Hinss) and emotion (GAMEEMO) predictions are only combined later, at the
decision level (src/fusion.py).

Dataflow for one run:

    cache .npz ──► EEGData (X, y, subject, session, ...)   one dataset; windows = 2 s
        │  optional: 14-channel subset, 30 Hz low-pass (no-gamma ablation)
        ▼
    representation (non-learned, per window)
        bp_*      : band-power features  (n, n_features)
        ts_*/mdm  : OAS covariances (n, ch, ch)
        eegnet/shallow : raw windows at 128 Hz (n, ch, 256)
        │  scaling = subject-calibrated → z-score per calibration unit (subject-session)
        │  align                       → re-centering (covariances) / Euclidean alignment (deep)
        ▼
    folds (scheme) ──► make_estimator(fold) ──► fit on train ──► predict_proba on test
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .config import CFG, fingerprint
from .data import gameemo, hinss
from .data.common import EEGData
from .features import band_power_features, covariances
from .models import classical
from .transforms import lowpass, per_group_euclidean_align, per_group_recenter, per_group_zscore

MODELS = ["dummy", "bp_lr", "bp_lda", "bp_rf", "bp_svm", "ts_lr", "mdm", "eegnet", "shallow"]
DEEP = {"eegnet", "shallow"}
BANDPOWER = {"bp_lr", "bp_lda", "bp_rf", "bp_svm"}
ITERATIVE = {"eegnet", "shallow", "bp_lr", "ts_lr"}  # models with resumable 25/50/75% checkpoints
CALIBRATABLE = {"bp_lda", "bp_rf", "mdm", "eegnet", "shallow"}  # bp_svm is always calibrated
SCHEMES = ["cross_session", "loso"]
SCALINGS = ["train-only", "subject-calibrated"]
# Bump when code changes what a fold produces (not just config values), so results
# and weights written by older code are flagged as stale instead of being resumed.
PIPELINE_VERSION = 2
TASKS = {"hinss": list(CFG["hinss"]["tasks"]), "gameemo": list(CFG["gameemo"]["tasks"])}
DEFAULT_TASK = {"hinss": "workload", "gameemo": "valence"}


@dataclass
class RunConfig:
    dataset: str                       # hinss | gameemo
    model: str                         # one of MODELS
    scheme: str                        # cross_session | loso
    scaling: str = "train-only"        # train-only | subject-calibrated
    task: str = "workload"             # hinss: workload | workload_high; gameemo: valence | arousal | game
    align: bool = False                # re-centering (Riemannian) / EA (deep models)
    calibrate: bool = False            # probability calibration on held-out training subjects
    channels14: bool = False           # Hinss: keep the 14 GAMEEMO channels
    no_gamma: bool = False             # GAMEEMO: drop 30-45 Hz
    subjects: list[int] | None = None  # restrict subjects (smoke tests)
    max_folds: int | None = None
    max_epochs: int | None = None      # override deep-model max_epochs (smoke tests)
    tag: str = ""
    seed: int = CFG["seed"]
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        assert self.dataset in TASKS, f"dataset must be one of {list(TASKS)}"
        assert self.model in MODELS, f"model must be one of {MODELS}"
        assert self.scheme in SCHEMES and self.scaling in SCALINGS
        if self.task not in TASKS[self.dataset]:
            if self.dataset == "hinss" and self.task in ("valence", "arousal", "game"):
                self.task = "workload"  # old default
            else:
                raise ValueError(f"{self.dataset} task must be one of {TASKS[self.dataset]}")
        if self.dataset == "gameemo":
            assert self.scheme == "loso", "GAMEEMO has one session per subject: use loso"
        if self.align and self.model not in ("ts_lr", "mdm") and self.model not in DEEP:
            raise ValueError("--align applies to ts_lr, mdm, eegnet and shallow only")
        if self.calibrate and self.model not in CALIBRATABLE:
            raise ValueError(f"--calibrate applies to {sorted(CALIBRATABLE)} "
                             "(bp_svm is always calibrated; bp_lr/ts_lr are logistic regressions)")

    @property
    def name(self) -> str:
        if self.dataset == "hinss":
            ds = "hinss" if self.task == "workload" else f"hinss-{self.task}"
        else:
            ds = f"gameemo-{self.task}"
        model = self.model + ({"eegnet": "+ea", "shallow": "+ea"}.get(self.model, "+rc") if self.align else "")
        if self.calibrate:
            model += "+cal"
        parts = [ds, model, self.scheme, self.scaling]
        if self.channels14:
            parts.append("14ch")
        if self.no_gamma:
            parts.append("nogamma")
        if self.seed != CFG["seed"]:
            parts.append(f"seed{self.seed}")
        if self.tag:
            parts.append(self.tag)
        return "_".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        """Everything that changes what a fold produces. max_folds and tag do not."""
        run = {k: v for k, v in self.to_dict().items() if k not in ("max_folds", "tag")}
        sections = ["window", "features", "tuning", "linear_sgd", "random_forest", "svm",
                    "calibration", "eegnet", "checkpoint_fractions", self.dataset]
        return fingerprint(PIPELINE_VERSION, run, {k: CFG[k] for k in sections})


def load_data(cfg: RunConfig) -> EEGData:
    if cfg.dataset == "hinss":
        sfreq = CFG["hinss"]["sfreq_eegnet"] if cfg.model in DEEP else CFG["hinss"]["sfreq"]
        chans = CFG["hinss"]["channels_14"] if cfg.channels14 else None
        return hinss.load(subjects=cfg.subjects, sfreq=sfreq, channels=chans, task=cfg.task)
    return gameemo.load(subjects=cfg.subjects, target=cfg.task)


def calibration_units(data: EEGData) -> np.ndarray:
    """One calibration unit = one subject-session (GAMEEMO has one session)."""
    return data.subject * 10 + data.session


def high_class(data: EEGData) -> int | None:
    """Index of the class the joint-state rule treats as high workload (Hinss only)."""
    if data.dataset != "hinss":
        return None  # GAMEEMO arousal also has a class called "high"; it is not workload
    for name in ("high", "difficult"):
        if name in data.class_names:
            return data.class_names.index(name)
    return None


def build_inputs(cfg: RunConfig, data: EEGData) -> tuple[np.ndarray, str]:
    """Return (Z, input_kind) where input_kind is 'features', 'raw', 'cov' or 'cov_aligned'."""
    X = data.X
    units = calibration_units(data)
    raw_model = cfg.model in ("ts_lr", "mdm") or cfg.model in DEEP
    if cfg.no_gamma and raw_model:
        X = lowpass(X, data.sfreq, 30.0)

    if cfg.model in BANDPOWER:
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
    if cfg.align and cfg.model in DEEP:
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
                # Deep models: other subjects (both sessions) + the target's other session.
                train = own | (data.subject != s) if cfg.model in DEEP else own
                folds.append(dict(id=f"S{s:02d}_ses{tr_ses}to{te_ses}", test_subject=int(s),
                                  test_session=te_ses, train=train, test=test))
    for f in folds:  # the guarantee everything else relies on
        assert not (f["train"] & f["test"]).any(), f"fold {f['id']}: train/test overlap"
        if cfg.scheme == "loso":
            assert f["test_subject"] not in set(data.subject[f["train"]].tolist())
    if cfg.max_folds:
        folds = folds[: cfg.max_folds]
    return folds


def make_estimator(cfg: RunConfig, input_kind: str, n_classes: int, fold_dir=None, fold=None):
    tune = cfg.scheme == "loso"
    chan_scale = cfg.scaling == "train-only" and input_kind != "cov_aligned"
    meta = {"run": cfg.to_dict(), "run_name": cfg.name, "fingerprint": cfg.fingerprint(),
            "fold": {k: fold[k] for k in ("id", "test_subject", "test_session")} if fold else None}
    fold_dir = str(fold_dir) if fold_dir else None
    if cfg.model == "dummy":
        return classical.make_dummy()
    if cfg.model == "bp_lr":
        return classical.make_bp_lr(tune=tune, fold_dir=fold_dir, meta=meta)
    if cfg.model == "bp_lda":
        return classical.make_bp_lda(calibrate=cfg.calibrate)
    if cfg.model == "bp_rf":
        return classical.make_bp_rf(calibrate=cfg.calibrate, seed=cfg.seed)
    if cfg.model == "bp_svm":
        return classical.make_bp_svm(seed=cfg.seed)
    if cfg.model == "ts_lr":
        return classical.make_ts_lr(tune=tune, input_kind=input_kind, channel_scale=chan_scale,
                                    fold_dir=fold_dir, meta=meta)
    if cfg.model == "mdm":
        return classical.make_mdm(input_kind=input_kind, channel_scale=chan_scale, calibrate=cfg.calibrate)
    if cfg.model in DEEP:
        from .models.eegnet import EEGNetClassifier

        E = CFG["eegnet"]
        drop = E["dropout_loso"] if cfg.scheme == "loso" else E["dropout_cross_session"]
        return EEGNetClassifier(
            n_classes=n_classes, drop_prob=drop, max_epochs=cfg.max_epochs or E["max_epochs"],
            seed=cfg.seed, channel_scale=chan_scale, fold_dir=fold_dir, meta=meta,
            arch=cfg.model, calibrate=cfg.calibrate)
    raise ValueError(cfg.model)
