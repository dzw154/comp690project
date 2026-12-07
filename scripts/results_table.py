"""Print every run in results/ as one markdown table (the headline numbers to report).

    python scripts/results_table.py                    # all runs
    python scripts/results_table.py --filter hinss     # runs whose name contains "hinss"
    python scripts/results_table.py --csv results/table.csv

Columns: balanced accuracy mean ± SD over held-out subjects (worst subject), macro F1,
high-workload precision/recall (Hinss), ECE, recording-level balanced accuracy
(GAMEEMO), permutation chance threshold (if run with --permutations), chance level.
Runs written before the metrics update show "-" for the new columns.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CFG  # noqa: E402


def _ms(s: dict, key: str, worst: bool = False) -> str:
    if key not in s:
        return "-"
    v = s[key]
    out = f"{v['mean']:.3f} ± {v['std']:.3f}"
    return out + (f" ({v['worst']:.2f})" if worst and "worst" in v else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="")
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()
    header = ["Run", "Subj", "Folds", "Done", "Bal. acc ± SD (worst)", "Macro F1", "High prec", "High rec",
              "ECE", "Rec-level bal. acc", "Perm. 95%", "Chance", "ms/window"]
    rows = []
    for p in sorted(CFG["results_dir"].glob("*.json")):
        if p.stem.endswith("_permutation") or a.filter not in p.stem:
            continue
        r = json.loads(p.read_text())
        if not r.get("summary"):
            continue
        s = r["summary"]
        rec = r.get("recording_level", {}).get("balanced_accuracy")
        perm = r.get("permutation", {}).get("threshold_95")
        ms = s.get("inference_ms_per_window")
        rows.append([r["run_name"], r.get("n_subjects", "-"), s["n_folds"], "yes" if r["complete"] else "no",
                     _ms(s, "balanced_accuracy", worst=True), _ms(s, "f1_macro"),
                     _ms(s, "high_precision"), _ms(s, "high_recall"), _ms(s, "ece"),
                     "-" if rec is None else f"{rec:.3f}", "-" if perm is None else f"{perm:.3f}",
                     f"{r['chance']:.2f}", "-" if ms is None else f"{ms:.2f}"])
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([header] + rows)
        print(f"\nwritten {a.csv}")


if __name__ == "__main__":
    main()
