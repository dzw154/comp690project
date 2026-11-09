"""Evaluate a saved model on its own fold's test data.

Works for EEGNet checkpoints (ckpt_025/050/075.pt or final.pt) and for the
classical models' model.joblib. The run configuration and fold are read from the
file, so the test data is rebuilt exactly as during training.

    python scripts/eval_checkpoint.py model_weights/<run>/fold_S01/ckpt_050.pt
    python scripts/eval_checkpoint.py model_weights/<run>/fold_S01/model.joblib
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import checkpoint as ck  # noqa: E402
from src.metrics import fold_metrics  # noqa: E402
from src.pipeline import RunConfig, build_inputs, load_data, make_folds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    a = ap.parse_args()

    if a.path.suffix == ".joblib":
        import joblib

        obj = joblib.load(a.path)
        run_d, fold_info, est = obj["run"], obj["fold"], obj["estimator"]
        label = "final"
    else:
        from src.models.eegnet import EEGNetClassifier

        st = ck.load(a.path)
        run_d, fold_info = st["meta"]["run"], st["meta"]["fold"]
        est = EEGNetClassifier(n_classes=st["hparams"]["n_outputs"]).load_state(st)
        label = f"epoch {st['epoch']}/{st['max_epochs']}" + (" (final, best-val weights)" if st.get("final") else "")

    cfg = RunConfig(**{k: v for k, v in run_d.items()})
    cfg.max_folds = None
    data = load_data(cfg)
    Z, _ = build_inputs(cfg, data)
    fold = next(f for f in make_folds(cfg, data) if f["id"] == fold_info["id"])
    te = fold["test"]
    m = fold_metrics(data.y[te], est.predict_proba(Z[te]).argmax(1), len(data.class_names))
    print(f"{a.path} [{label}] fold {fold['id']}, {te.sum()} test windows")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, indent=1))


if __name__ == "__main__":
    main()
