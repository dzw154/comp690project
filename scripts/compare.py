"""Paired comparison of two runs over matched folds (e.g. with vs without
re-centering), using a two-sided Wilcoxon signed-rank test on balanced accuracy.

    python scripts/compare.py results/A.json results/B.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--metric", default="balanced_accuracy")
    a = ap.parse_args()
    A, B = (json.loads(p.read_text()) for p in (a.a, a.b))
    fa = {f["id"]: f["metrics"][a.metric] for f in A["folds"]}
    fb = {f["id"]: f["metrics"][a.metric] for f in B["folds"]}
    ids = sorted(set(fa) & set(fb))
    x, y = np.array([fa[i] for i in ids]), np.array([fb[i] for i in ids])
    stat, p = wilcoxon(x, y)
    print(f"{A['run_name']}: {x.mean():.3f} +/- {x.std(ddof=1):.3f}")
    print(f"{B['run_name']}: {y.mean():.3f} +/- {y.std(ddof=1):.3f}")
    print(f"{len(ids)} paired folds, mean difference {np.mean(y - x):+.3f}, Wilcoxon W={stat:.1f}, p={p:.4f}")


if __name__ == "__main__":
    main()
