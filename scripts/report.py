"""Detailed report of one run: everything the technical report needs for that model.

    python scripts/report.py results/hinss_ts_lr+rc_loso_train-only.json
    python scripts/report.py results/gameemo-valence_eegnet_loso_train-only.json --plot

Prints: data (subjects, class support, split), headline metrics (mean ± SD, worst
subject), per-class precision/recall, pooled confusion matrix, high-workload
precision/recall, calibration (ECE, Brier, log loss), accuracy vs coverage after a
confidence threshold, recording-level vote (GAMEEMO), per-subject balanced accuracy,
permutation threshold, and inference time. --plot also saves the confusion matrix
and a reliability diagram next to the JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    r = json.loads(a.path.read_text())
    s, names = r["summary"], r["class_names"]
    k = len(names)
    print(f"# {r['run_name']}\n")
    print(f"dataset {r['dataset']}, task {r.get('task', '?')}, scheme {r['config']['scheme']}, "
          f"scaling {r['config']['scaling']}, {r.get('n_subjects', '?')} subjects, {s['n_folds']} folds"
          f"{'' if r['complete'] else '  (INCOMPLETE)'}")
    if "fingerprint" not in r:
        print("NOTE: written by the pre-update code (no calibration / high-workload metrics)")
    if "class_support" in r:
        print("class support (windows): " + ", ".join(f"{n} {c}" for n, c in zip(names, r["class_support"])))
    if r.get("calibration_assumption"):
        print("NOTE: uses the test subject's unlabeled data (subject-calibrated scaling / alignment)")
    print(f"chance {r['chance']:.3f}"
          + (f", permutation 95th percentile {r['permutation']['threshold_95']:.3f} "
             f"(p = {r['permutation']['p_value']:.4f})" if "permutation" in r else ", no permutation test yet"))

    print("\n## Headline (mean ± SD over held-out folds; worst fold)")
    for m in ["balanced_accuracy", "accuracy", "f1_macro", "precision_macro", "recall_macro",
              "high_precision", "high_recall", "high_f1", "ece", "brier", "log_loss"]:
        if m in s:
            v = s[m]
            worst = f"   worst {v['worst']:.3f} ({v['worst_fold']})" if "worst" in v else ""
            print(f"  {m:18s} {v['mean']:.3f} ± {v['std']:.3f}{worst}")

    if "recall_per_class" in s:
        print("\n## Per class (mean over folds)")
        prec = np.mean([f["metrics"]["precision_per_class"] for f in r["folds"]], axis=0)
        for i, n in enumerate(names):
            print(f"  {n:12s} recall {s['recall_per_class'][i]:.3f}  precision {prec[i]:.3f}")

    cm = np.array(s["confusion_matrix_pooled"])
    print("\n## Confusion matrix (pooled; rows = true, cols = predicted; row %)")
    print("  " + " " * 12 + "".join(f"{n[:10]:>12s}" for n in names))
    for i, n in enumerate(names):
        row = cm[i] / max(cm[i].sum(), 1) * 100
        print(f"  {n[:12]:12s}" + "".join(f"{c:7d} {p:3.0f}%" for c, p in zip(cm[i], row)))

    if "coverage" in s:
        print("\n## Accuracy vs coverage (confidence gate)")
        for c in s["coverage"]:
            ba = "-" if c["balanced_accuracy"] is None else f"{c['balanced_accuracy']:.3f}"
            print(f"  p_max >= {c['threshold']:.2f}: coverage {c['coverage']:.3f}, balanced accuracy {ba}")

    if "recording_level" in r:
        rl = r["recording_level"]
        print(f"\n## Recording level (majority vote, {rl['n_recordings']} recordings)")
        print(f"  balanced accuracy {rl['balanced_accuracy']:.3f}, macro F1 {rl['f1_macro']:.3f}")

    print("\n## Per held-out fold")
    for f in r["folds"]:
        m = f["metrics"]
        extra = f", ece {m['ece']:.3f}" if "ece" in m else ""
        print(f"  {f['id']:16s} bal_acc {m['balanced_accuracy']:.3f}  f1 {m['f1_macro']:.3f}{extra}  "
              f"(n_test {f['n_test']}, fit {f['fit_seconds']:.0f}s)")
    if "inference_ms_per_window" in s:
        print(f"\ninference {s['inference_ms_per_window']:.3f} ms/window (batched, this machine)")

    if a.plot:
        _plot(r, cm, names, a.path)


def _plot(r, cm, names, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax = axes[0]
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalized)")

    y = np.concatenate([f["y_true"] for f in r["folds"]])
    p = np.concatenate([np.asarray(f["proba"]) for f in r["folds"]])
    conf, correct = p.max(1), (p.argmax(1) == y)
    bins = np.linspace(0, 1, 11)
    idx = np.minimum(np.digitize(conf, bins) - 1, 9)
    xs, ys = [], []
    for b in range(10):
        m = idx == b
        if m.sum() >= 20:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect calibration")
    ax.plot(xs, ys, marker="o", label="model")
    ax.set_xlabel("confidence (max probability)")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Reliability diagram")
    ax.legend(loc="upper left")
    fig.suptitle(r["run_name"])
    fig.tight_layout()
    out = path.with_name(path.stem + "_report.png")
    fig.savefig(out, dpi=130)
    print(f"\nplot saved to {out}")


if __name__ == "__main__":
    main()
