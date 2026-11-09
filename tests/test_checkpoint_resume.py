"""Checks that resuming EEGNet from the 50% checkpoint reproduces an
uninterrupted run exactly (same weights, same loss history).

    python tests/test_checkpoint_resume.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import checkpoint as ck  # noqa: E402
from src.models.eegnet import EEGNetClassifier  # noqa: E402


def main() -> None:
    rng = np.random.RandomState(0)
    X = rng.randn(600, 14, 256).astype(np.float32)
    y = rng.randint(0, 2, 600)
    groups = np.repeat(np.arange(6), 100)
    tmp = Path(tempfile.mkdtemp())
    try:
        kw = dict(n_classes=2, max_epochs=8, patience=100, verbose=False)
        full = EEGNetClassifier(fold_dir=str(tmp / "full"), **kw).fit(X, y, groups)
        saved = sorted(p.name for p in (tmp / "full").iterdir())
        assert saved == ["ckpt_025.pt", "ckpt_050.pt", "ckpt_075.pt", "final.pt"], saved

        (tmp / "resumed").mkdir()
        shutil.copy(tmp / "full" / "ckpt_050.pt", tmp / "resumed" / "ckpt_050.pt")
        res = EEGNetClassifier(fold_dir=str(tmp / "resumed"), **kw).fit(X, y, groups)

        a = ck.load(tmp / "full" / "final.pt")
        b = ck.load(tmp / "resumed" / "final.pt")
        for k in a["model_state"]:
            assert torch.equal(a["model_state"][k], b["model_state"][k]), k
        assert [h["val_loss"] for h in a["history"]] == [h["val_loss"] for h in b["history"]]
        assert np.allclose(full.predict_proba(X[:50]), res.predict_proba(X[:50]))

        st = ck.load(tmp / "full" / "ckpt_050.pt")
        assert st["epoch"] == 4 and "optimizer_state" in st and "rng" in st
        print("OK: checkpoints at 25/50/75%, resume from 50% matches the uninterrupted run exactly")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
