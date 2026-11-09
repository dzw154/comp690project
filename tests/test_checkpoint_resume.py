"""Checks, for every checkpointed model type, that
  * <Model>_checkpoint_25%/50%/75% and <Model>_final files are written, and
  * resuming from the 50% checkpoint reproduces an uninterrupted run exactly.

    python tests/test_checkpoint_resume.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import checkpoint as ck  # noqa: E402
from src.models.eegnet import EEGNetClassifier  # noqa: E402
from src.models.incremental import CheckpointedPipeline, EpochLogReg  # noqa: E402

EXPECTED = ["{m}_checkpoint_25%{e}", "{m}_checkpoint_50%{e}", "{m}_checkpoint_75%{e}", "{m}_final{e}"]


def _expect(d: Path, model: str, ext: str) -> None:
    got = sorted(p.name for p in d.iterdir())
    want = sorted(s.format(m=model, e=ext) for s in EXPECTED)
    assert got == want, got


def test_eegnet(tmp: Path) -> None:
    rng = np.random.RandomState(0)
    X = rng.randn(600, 14, 256).astype(np.float32)
    y = rng.randint(0, 2, 600)
    groups = np.repeat(np.arange(6), 100)
    kw = dict(n_classes=2, max_epochs=8, patience=100, verbose=False)
    full = EEGNetClassifier(fold_dir=str(tmp / "full"), **kw).fit(X, y, groups)
    _expect(tmp / "full", "EEGNet", ".pt")
    (tmp / "resumed").mkdir()
    shutil.copy(tmp / "full" / "EEGNet_checkpoint_50%.pt", tmp / "resumed")
    res = EEGNetClassifier(fold_dir=str(tmp / "resumed"), **kw).fit(X, y, groups)
    a, b = ck.load(tmp / "full" / "EEGNet_final.pt"), ck.load(tmp / "resumed" / "EEGNet_final.pt")
    for k in a["model_state"]:
        assert torch.equal(a["model_state"][k], b["model_state"][k]), k
    assert np.allclose(full.predict_proba(X[:50]), res.predict_proba(X[:50]))
    st = ck.load(tmp / "full" / "EEGNet_checkpoint_50%.pt")
    assert st["epoch"] == 4 and "optimizer_state" in st and "rng" in st


def test_logreg(tmp: Path) -> None:
    rng = np.random.RandomState(1)
    X = rng.randn(900, 40)
    y = (X[:, 0] + 0.5 * rng.randn(900) > 0).astype(int) + (X[:, 1] > 1)
    groups = np.repeat(np.arange(9), 100)

    def make(d):
        pipe = Pipeline([("scale", StandardScaler()), ("clf", EpochLogReg(C=1.0, max_epochs=20))])
        return CheckpointedPipeline(pipe, "BandPowerLR", tune=True, fold_dir=str(d), verbose=False)

    full = make(tmp / "lr_full").fit(X, y, groups)
    _expect(tmp / "lr_full", "BandPowerLR", ".joblib")
    (tmp / "lr_res").mkdir()
    shutil.copy(tmp / "lr_full" / "BandPowerLR_checkpoint_50%.joblib", tmp / "lr_res")
    res = make(tmp / "lr_res").fit(X, y, groups)
    a = joblib.load(tmp / "lr_full" / "BandPowerLR_final.joblib")["pipeline"].steps[-1][1].clf_
    b = joblib.load(tmp / "lr_res" / "BandPowerLR_final.joblib")["pipeline"].steps[-1][1].clf_
    assert np.array_equal(a.coef_, b.coef_) and np.array_equal(a.intercept_, b.intercept_)
    assert np.allclose(full.predict_proba(X), res.predict_proba(X))
    st = joblib.load(tmp / "lr_full" / "BandPowerLR_checkpoint_25%.joblib")
    assert st["epoch"] == 5 and st["best_params"] is not None


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    try:
        test_eegnet(tmp)
        print("OK EEGNet: 25/50/75% + final written; resume from 50% matches uninterrupted run")
        test_logreg(tmp)
        print("OK epoch-trained LR: 25/50/75% + final written; resume from 50% matches uninterrupted run")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
