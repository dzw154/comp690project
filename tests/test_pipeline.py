"""Regression tests for the dataset/pipeline fixes (synthetic data, no datasets needed).

    python tests/test_pipeline.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.common import EEGData, check_window, concat  # noqa: E402
from src.evaluate import permute_recording_labels, training_groups  # noqa: E402
from src.metrics import coverage_curve, ece, proba_metrics  # noqa: E402
from src.pipeline import RunConfig, make_folds  # noqa: E402


def _data(dataset="gameemo", n_subj=4, n_rec=4, n_win=20, ch=14, sfreq=128.0, labels=(0, 1, 0, 1)):
    rng = np.random.RandomState(0)
    n = n_subj * n_rec * n_win
    subj = np.repeat(np.arange(1, n_subj + 1), n_rec * n_win)
    rec_idx = np.tile(np.repeat(np.arange(n_rec), n_win), n_subj)
    return EEGData(
        X=rng.randn(n, ch, int(2 * sfreq)).astype(np.float32),
        y=np.asarray(labels)[rec_idx], subject=subj, session=np.ones(n, int),
        recording=np.array([f"s{s}_r{r}" for s, r in zip(subj, rec_idx)]),
        order=np.tile(np.arange(n_win), n_subj * n_rec),
        ch_names=[f"C{i}" for i in range(ch)], sfreq=sfreq,
        class_names=["negative", "positive"] if max(labels) == 1 else ["easy", "medium", "difficult"],
        dataset=dataset)


def test_concat_refuses_mixed_datasets():
    g = _data("gameemo")
    h = _data("hinss", ch=61, sfreq=250.0, n_rec=3, labels=(0, 1, 2))
    try:
        concat([g, h])
    except ValueError:
        pass
    else:
        raise AssertionError("concat of GAMEEMO and Hinss must fail")
    assert len(concat([g, g])) == 2 * len(g)


def test_window_contract():
    check_window(_data())                                   # 14 x 256 @ 128 Hz
    check_window(_data("hinss", ch=61, sfreq=250.0, n_rec=3, labels=(0, 1, 2)))  # 61 x 500 @ 250 Hz
    bad = _data()
    bad.X = bad.X[:, :, :200]
    try:
        check_window(bad)
    except ValueError:
        return
    raise AssertionError("a 200-sample window must fail the 2 s contract")


def test_recording_level_permutation():
    d = _data()
    rng = np.random.RandomState(0)
    for _ in range(20):
        y = permute_recording_labels(d, rng)
        for r in np.unique(d.recording):  # one label per recording
            assert len(np.unique(y[d.recording == r])) == 1
        for s in np.unique(d.subject):    # class balance per subject kept
            assert np.array_equal(np.bincount(y[d.subject == s]), np.bincount(d.y[d.subject == s]))


def test_training_groups():
    d = _data()
    many = training_groups(d, np.ones(len(d), bool))
    assert np.array_equal(many, d.subject)
    one = training_groups(d, d.subject == 1)  # single subject -> contiguous chunks, never mixing recordings
    rec = d.recording[d.subject == 1]
    for g in np.unique(one):
        assert len(np.unique(rec[one == g])) == 1


def test_loso_folds_disjoint():
    d = _data()
    cfg = RunConfig(dataset="gameemo", model="bp_lr", scheme="loso", task="valence")
    for f in make_folds(cfg, d):
        assert f["test_subject"] not in set(d.subject[f["train"]].tolist())
        assert not (f["train"] & f["test"]).any()


def test_metrics():
    y = np.array([0, 1, 2, 2, 1, 0])
    perfect = np.eye(3)[y]
    assert ece(y, perfect) < 1e-9
    m = proba_metrics(y, perfect, 3, high_class=2)
    assert m["high_recall"] == 1.0 and m["high_precision"] == 1.0 and m["brier"] < 1e-6
    unif = np.full((6, 3), 1 / 3)
    assert abs(proba_metrics(y, unif, 3)["brier"] - 2 / 3) < 1e-6
    cov = coverage_curve(y, unif, [0.5])
    assert cov[0]["coverage"] == 0.0


def test_group_calibrated():
    from src.models.classical import make_bp_svm, make_bp_rf

    rng = np.random.RandomState(0)
    X = rng.randn(300, 10)
    y = (X[:, 0] > 0).astype(int)
    groups = np.repeat(np.arange(6), 50)
    for est in (make_bp_svm(), make_bp_rf(calibrate=True)):
        p = est.fit(X, y, groups=groups).predict_proba(X)
        assert p.shape == (300, 2) and np.allclose(p.sum(1), 1)
        assert (p.argmax(1) == y).mean() > 0.8


def test_inference_cov_models(tmp: Path):
    """Regression: ts_lr is trained on precomputed covariances; StatePredictor must
    compute them from a raw window instead of crashing."""
    import joblib

    from src.features import covariances
    from src.inference import StatePredictor
    from src.models.classical import make_ts_lr

    d = _data(n_subj=3)
    C = covariances(d.X)
    meta = {"run": RunConfig(dataset="gameemo", model="ts_lr", scheme="loso", task="valence").to_dict(),
            "ch_names": d.ch_names, "sfreq": d.sfreq, "class_names": d.class_names, "input_kind": "cov",
            "fold": {"id": "S01"}}
    est = make_ts_lr(input_kind="cov", channel_scale=True, fold_dir=str(tmp / "ts"), meta=meta)
    est.pipeline.steps[-1][1].max_epochs = 4
    est.verbose = False
    est.fit(C, d.y)
    sp = StatePredictor(tmp / "ts" / "TangentSpaceLR_final.joblib")
    out = sp.update(d.X[0])
    assert len(out["proba"]) == 2 and abs(sum(out["proba"]) - 1) < 1e-6
    # channel reordering by name, and a wrong-shaped window is rejected
    perm = list(reversed(d.ch_names))
    out2 = StatePredictor(tmp / "ts" / "TangentSpaceLR_final.joblib").update(d.X[0][::-1], ch_names=perm)
    assert np.allclose(out["proba"], out2["proba"], atol=1e-5)
    try:
        sp.update(d.X[0][:, :100])
    except ValueError:
        pass
    else:
        raise AssertionError("short window must be rejected")
    joblib.dump  # noqa: B018 (imported for clarity: files are project-written pickles)


def test_shallow_and_temperature(tmp: Path):
    from src.models.eegnet import EEGNetClassifier

    rng = np.random.RandomState(0)
    X = rng.randn(300, 14, 256).astype(np.float32)
    y = rng.randint(0, 2, 300)
    groups = np.repeat(np.arange(6), 50)
    est = EEGNetClassifier(n_classes=2, max_epochs=2, verbose=False, arch="shallow", calibrate=True,
                           fold_dir=str(tmp / "sh")).fit(X, y, groups)
    assert (tmp / "sh" / "ShallowNet_final.pt").exists()
    assert est.temperature_ > 0
    p = est.predict_proba(X[:10])
    assert p.shape == (10, 2) and np.allclose(p.sum(1), 1, atol=1e-5)
    again = EEGNetClassifier(n_classes=2, fold_dir=str(tmp / "sh"), verbose=False, arch="shallow").fit(X, y, groups)
    assert np.allclose(again.predict_proba(X[:10]), p, atol=1e-6)  # final file reload keeps T


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    tests = [test_concat_refuses_mixed_datasets, test_window_contract, test_recording_level_permutation,
             test_training_groups, test_loso_folds_disjoint, test_metrics, test_group_calibrated,
             lambda: test_inference_cov_models(tmp), lambda: test_shallow_and_temperature(tmp)]
    names = ["concat guard", "2 s window contract", "recording-level permutation", "training groups",
             "LOSO folds disjoint", "metrics", "grouped calibration (svm, rf)",
             "inference for covariance models", "ShallowNet + temperature scaling"]
    try:
        for name, t in zip(names, tests):
            t()
            print(f"OK {name}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
