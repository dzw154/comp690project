"""Evaluate a saved model on its own fold's test data.

Works for every saved file: <Model>_checkpoint_<p>%.{pt,joblib} and
<Model>_final.{pt,joblib}. The run configuration and fold are read from the file,
so the test data is rebuilt exactly as during training. Pass several files from
the same fold to compare training amounts.

    python scripts/eval_checkpoint.py "model_weights/<run>/fold_S01/EEGNet_checkpoint_50%.pt"
    python scripts/eval_checkpoint.py model_weights/<run>/fold_S01/*.joblib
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
    ap.add_argument("paths", type=Path, nargs="+")
    a = ap.parse_args()
    cache = {}
    for path in sorted(a.paths, key=_order):
        est, run_d, fold_info, label = load_any(path)
        key = (json.dumps(run_d, sort_keys=True), fold_info["id"])
        if key not in cache:
            cfg = RunConfig(**run_d)
            cfg.max_folds = None
            data = load_data(cfg)
            Z, _ = build_inputs(cfg, data)
            fold = next(f for f in make_folds(cfg, data) if f["id"] == fold_info["id"])
            cache[key] = (Z[fold["test"]], data.y[fold["test"]], len(data.class_names))
        Zt, yt, k = cache[key]
        m = fold_metrics(yt, est.predict_proba(Zt).argmax(1), k)
        print(f"{path.name:38s} [{label:>28s}] fold {fold_info['id']}: bal_acc {m['balanced_accuracy']:.4f}  "
              f"acc {m['accuracy']:.4f}  f1 {m['f1_macro']:.4f}  ({len(yt)} windows)")


def _order(p: Path) -> tuple:
    stem = p.stem
    if "_checkpoint_" in stem:
        return (str(p.parent), int(stem.rsplit("_", 1)[1].rstrip("%")))
    return (str(p.parent), 1000)


def load_any(path: Path):
    """Return (estimator, run config dict, fold info, label). Files are written by
    this project only (joblib/torch pickles)."""
    if path.suffix == ".joblib":
        import joblib

        obj = joblib.load(path)
        if obj.get("kind") == "epoch_logreg":
            label = "final" if obj.get("final") else f"epoch {obj['epoch']}/{obj['max_epochs']}"
            return obj["pipeline"], obj["meta"]["run"], obj["meta"]["fold"], label
        return obj["estimator"], obj["run"], obj["fold"], "final (single fit)"
    from src.models.eegnet import EEGNetClassifier

    st = ck.load(path)
    est = EEGNetClassifier(n_classes=st["hparams"]["n_outputs"]).load_state(st)
    label = "final, best-val weights" if st.get("final") else f"epoch {st['epoch']}/{st['max_epochs']}"
    return est, st["meta"]["run"], st["meta"]["fold"], label


if __name__ == "__main__":
    main()
