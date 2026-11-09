"""Print every finished run in results/ as a markdown table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CFG  # noqa: E402


def main() -> None:
    rows = []
    for p in sorted(CFG["results_dir"].glob("*.json")):
        if p.stem.endswith("_permutation"):
            continue
        r = json.loads(p.read_text())
        if not r.get("summary"):
            continue
        s = r["summary"]
        rec = r.get("recording_level", {}).get("balanced_accuracy")
        rows.append((r["run_name"], s["n_folds"], "yes" if r["complete"] else "no",
                     f"{s['balanced_accuracy']['mean']:.3f} ± {s['balanced_accuracy']['std']:.3f}",
                     f"{s['f1_macro']['mean']:.3f} ± {s['f1_macro']['std']:.3f}",
                     f"{r['chance']:.2f}", "" if rec is None else f"{rec:.3f}"))
    print("| Run | Folds | Complete | Balanced accuracy | Macro F1 | Chance | Recording-level bal. acc. |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")


if __name__ == "__main__":
    main()
