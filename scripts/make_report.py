"""Write a Markdown results report from every run in results/.

    python scripts/make_report.py                          # -> docs/model_results.md
    python scripts/make_report.py --out docs/results_2026-12-07.md

Re-run it whenever more runs finish; it only reads results/*.json.
Smoke-test runs (tag "smoke"/"bench"/"guardtest") and incomplete runs are listed separately.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CFG, REPO_ROOT  # noqa: E402

TASKS = [("hinss", "workload", "Hinss MATB-II workload, 3 classes (easy / medium / difficult)"),
         ("hinss", "workload_high", "Hinss MATB-II high workload, 2 classes (difficult vs easy+medium)"),
         ("gameemo", "valence", "GAMEEMO valence, 2 classes (G1 boring + G3 horror vs G2 calm + G4 funny)"),
         ("gameemo", "arousal", "GAMEEMO arousal, 2 classes (G1 + G2 vs G3 + G4)")]
TARGETS = {"workload": (0.50, "0.55–0.60"), "workload_high": (0.65, "0.70–0.75"),
           "valence": (0.60, "≥ 0.65, SD ≤ 0.12"), "arousal": (0.58, "0.62–0.68")}
MIDTERM = {"workload": "0.548 (ts_lr+rc)", "workload_high": "not run", "valence": "0.697 ± 0.166 (EEGNet)",
           "arousal": "not run"}
SKIP_TAGS = ("smoke", "bench", "guardtest")


def model_label(r: dict) -> str:
    c = r["config"]
    m = c["model"]
    if c.get("align"):
        m += "+ea" if m in ("eegnet", "shallow") else "+rc"
    if c.get("calibrate"):
        m += "+cal"
    if c.get("scaling") == "subject-calibrated":
        m += " (subj-cal)"
    if c.get("tag"):
        m += f" [{c['tag']}]"
    if c.get("seed", CFG["seed"]) != CFG["seed"]:
        m += f" seed{c['seed']}"
    return m


def ms(v: dict | None, worst: bool = False) -> str:
    if not v:
        return "–"
    s = f"{v['mean']:.3f} ± {v['std']:.3f}"
    return s + (f" ({v['worst']:.2f})" if worst and "worst" in v else "")


def load_runs() -> tuple[list[dict], list[dict]]:
    good, other = [], []
    for p in sorted(CFG["results_dir"].glob("*.json")):
        if p.stem.endswith("_permutation"):
            continue
        r = json.loads(p.read_text())
        if not r.get("summary") or "fingerprint" not in r:
            continue
        if any(t in (r["config"].get("tag") or "") for t in SKIP_TAGS):
            continue
        (good if r["complete"] else other).append(r)
    return good, other


def subject_stats(r: dict) -> dict:
    """Each held-out subject is one independent unit: bootstrap 95% CI of the mean over
    subjects, subjects above chance, and a one-sided Wilcoxon signed-rank test vs chance.
    This is the subject-level significance test used instead of label permutation."""
    from scipy.stats import wilcoxon

    ba = np.array([f["metrics"]["balanced_accuracy"] for f in r["folds"]])
    rng = np.random.default_rng(0)
    boot = [rng.choice(ba, len(ba)).mean() for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    diff = ba - r["chance"]
    p = float(wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else float("nan")
    return {"ci": (lo, hi), "above": int((diff > 0).sum()), "n": len(ba), "p": p}


def task_table(runs: list[dict], hinss: bool, gameemo: bool) -> list[str]:
    head = ["Model", "Balanced acc. ± SD (worst subject)", "95% CI (subjects)", "Subjects > chance",
            "Wilcoxon p", "Accuracy", "Macro F1", "Per-class recall"]
    if hinss:
        head += ["High-workload precision", "High-workload recall"]
    head += ["ECE", "Brier"]
    if gameemo:
        head += ["Recording-level bal. acc."]
    head += ["Perm. 95%", "ms/window"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    runs = sorted(runs, key=lambda r: -r["summary"]["balanced_accuracy"]["mean"])
    for r in runs:
        s = r["summary"]
        rec = " / ".join(f"{x:.2f}" for x in s.get("recall_per_class", []))
        st = subject_stats(r)
        pv = "–" if np.isnan(st["p"]) else f"{st['p']:.1e}"
        row = [model_label(r), ms(s["balanced_accuracy"], True), f"[{st['ci'][0]:.3f}, {st['ci'][1]:.3f}]",
               f"{st['above']}/{st['n']}", pv, ms(s["accuracy"]), ms(s["f1_macro"]), rec]
        if hinss:
            row += [ms(s.get("high_precision")), ms(s.get("high_recall"))]
        row += [ms(s.get("ece")), ms(s.get("brier"))]
        if gameemo:
            rl = r.get("recording_level", {}).get("balanced_accuracy")
            row += ["–" if rl is None else f"{rl:.3f}"]
        perm = r.get("permutation", {}).get("threshold_95")
        row += ["–" if perm is None else f"{perm:.3f}", f"{s.get('inference_ms_per_window', 0):.2f}"]
        lines.append("| " + " | ".join(row) + " |")
    return lines


def best_detail(r: dict) -> list[str]:
    s, names = r["summary"], r["class_names"]
    cm = np.array(s["confusion_matrix_pooled"])
    out = [f"**Best: `{model_label(r)}`** — confusion matrix pooled over held-out subjects "
           "(rows = true class, row-normalized):", "",
           "| true \\ predicted | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    for i, n in enumerate(names):
        row = cm[i] / max(cm[i].sum(), 1)
        out.append(f"| {n} | " + " | ".join(f"{x:.2f} ({c})" for x, c in zip(row, cm[i])) + " |")
    cov = [c for c in s.get("coverage", []) if c["threshold"] in (0.6, 0.7, 0.8)]
    if cov:
        parts = []
        for c in cov:
            ba = "–" if c["balanced_accuracy"] is None else f"{c['balanced_accuracy']:.3f}"
            parts.append(f"p ≥ {c['threshold']:.1f} keeps {100 * c['coverage']:.0f}% of windows at balanced acc. {ba}")
        out += ["", "Confidence gate (fusion threshold): " + "; ".join(parts) + "."]
    per = sorted(((f["metrics"]["balanced_accuracy"], f["id"]) for f in r["folds"]))
    out += ["", "Per held-out subject (balanced acc., sorted): "
            + ", ".join(f"{i} {v:.2f}" for v, i in per) + "."]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "model_results.md")
    a = ap.parse_args()
    good, partial = load_runs()
    L = [f"# Model results — {date.today().isoformat()}", "",
         "Generated by `scripts/make_report.py` from `results/*.json`; re-run it as more runs finish.", "",
         "## Setup", "",
         "- **Evaluation:** leave-one-subject-out (LOSO). Every fold tests one subject the model never saw; "
         "C search, probability calibration and early stopping use training subjects only. "
         "Mean ± SD is over held-out subjects; the worst subject is in brackets.",
         "- **Windows:** 2 s, 2 s hop, for both datasets. Hinss: 61 ch × 500 samples @ 250 Hz "
         "(128 Hz for the deep models), 15 subjects × 2 sessions, MATB-II blocks only. "
         "GAMEEMO: 14 ch × 256 samples @ 128 Hz, 20 of 28 subjects (8 excluded: >50% of windows over 150 µV "
         "peak-to-peak).",
         "- **Models:** `dummy` (always the most frequent class; must sit at chance), `bp_*` = log band power + "
         "logistic regression / shrinkage LDA / random forest / RBF SVM, `ts_lr+rc` = Riemannian tangent space + "
         "LR with per-subject re-centering, `eegnet` / `shallow` = EEGNet / ShallowFBCSPNet, `+cal` = probability "
         "calibration (temperature scaling on held-out training subjects).",
         "- **Metrics:** balanced accuracy is the headline (robust to class imbalance). Per-class recall is in "
         "class order. High-workload precision/recall = the 'difficult'/'high' class vs the rest, which drives "
         "false triggers / missed overload. ECE = expected calibration error (lower is better).",
         "- `+rc` / `+ea` / subject-calibrated runs use the test subject's *unlabeled* data for alignment "
         "(a calibration-recording assumption). `[mps]` runs trained on the Apple GPU (fast, not bit-reproducible).",
         ""]

    L += ["## Summary: best model per task", "",
          "| Task | Chance | Midterm best | Best now | Balanced acc. ± SD | Macro F1 | MVP floor | Target | Status |",
          "|---|---|---|---|---|---|---|---|---|"]
    by_task = {}
    for ds, task, title in TASKS:
        runs = [r for r in good if r["dataset"] == ds and r.get("task") == task]
        by_task[(ds, task)] = runs
        cand = [r for r in runs if r["config"]["model"] != "dummy"]
        floor, target = TARGETS[task]
        if not cand:
            L.append(f"| {ds}/{task} | – | {MIDTERM[task]} | not run yet | – | – | {floor:.2f} | {target} | pending |")
            continue
        b = max(cand, key=lambda r: r["summary"]["balanced_accuracy"]["mean"])
        ba = b["summary"]["balanced_accuracy"]["mean"]
        status = "meets MVP floor" if ba >= floor else "below MVP floor"
        L.append(f"| {ds}/{task} | {b['chance']:.2f} | {MIDTERM[task]} | `{model_label(b)}` | "
                 f"{ms(b['summary']['balanced_accuracy'])} | {ms(b['summary']['f1_macro'])} | "
                 f"{floor:.2f} | {target} | {status} |")
    L.append("")

    for ds, task, title in TASKS:
        runs = by_task[(ds, task)]
        L += [f"## {title}", ""]
        if not runs:
            L += ["No completed runs yet.", ""]
            continue
        r0 = runs[0]
        sup = ", ".join(f"{n} {c}" for n, c in zip(r0["class_names"], r0.get("class_support", [])))
        L += [f"{r0.get('n_subjects')} subjects; windows per class: {sup}; chance = {r0['chance']:.2f}.", ""]
        L += task_table(runs, hinss=ds == "hinss", gameemo=ds == "gameemo") + [""]
        cand = [r for r in runs if r["config"]["model"] != "dummy"]
        if cand:
            L += best_detail(max(cand, key=lambda r: r["summary"]["balanced_accuracy"]["mean"])) + [""]

    L += ["## Not finished yet", ""]
    if partial:
        for r in partial:
            s = r["summary"]
            L.append(f"- `{r['run_name']}`: {s['n_folds']} folds so far, balanced acc. "
                     f"{ms(s['balanced_accuracy'])} (partial, do not report)")
    else:
        L.append("- none")
    L += ["- Not started on this machine yet (queued or to do): permutation tests for the chosen models, "
          "extra seeds for the deep models.", "",
          "## Caveats for the report", "",
          "- Every label is a whole recording (one MATB block / one game), so a model can partly learn "
          "recording-level drift. LOSO removes subject leakage but not this; the recording-level permutation "
          "test (`--permutations 100`) gives the honest chance threshold.",
          "- Published GAMEEMO accuracies of 95–99% use random window splits (the same person in train and test); "
          "these LOSO numbers are not comparable to them.",
          "- No joint (workload × emotion) accuracy is reported: the datasets have different participants.", ""]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L), encoding="utf-8")
    print(f"written {a.out} ({len(good)} complete runs, {len(partial)} partial)")


if __name__ == "__main__":
    main()
