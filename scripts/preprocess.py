"""Build the .npz caches for both datasets (step 2 of the plan).

    python scripts/preprocess.py                 # both datasets, skip existing caches
    python scripts/preprocess.py --dataset hinss --subjects 1 2
    python scripts/preprocess.py --overwrite
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG  # noqa: E402
from src.data import gameemo, hinss  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hinss", "gameemo", "both"], default="both")
    ap.add_argument("--subjects", type=int, nargs="*")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.dataset in ("hinss", "both"):
        subs = args.subjects or hinss.available_subjects()
        for s in subs:
            for ses in CFG["hinss"]["sessions"]:
                t = time.time()
                hinss.build_cache(s, ses, overwrite=args.overwrite)
                print(f"hinss sub-{s:02d} ses-{ses}: {time.time() - t:.1f}s", flush=True)

    if args.dataset in ("gameemo", "both"):
        files = gameemo.recording_files()
        subs = args.subjects or sorted(files)
        rows = []
        for s in subs:
            t = time.time()
            rows += gameemo.build_cache(s, files[s], overwrite=args.overwrite)
            print(f"gameemo S{s:02d}: {time.time() - t:.1f}s", flush=True)
        if rows:
            import pandas as pd

            df = pd.DataFrame(rows)
            if gameemo.LOG_PATH.exists():
                old = pd.read_csv(gameemo.LOG_PATH)
                df = pd.concat([old[~old.subject.isin(df.subject)], df])
            df.sort_values(["subject", "game"]).to_csv(gameemo.LOG_PATH, index=False)
        if gameemo.LOG_PATH.exists():
            import pandas as pd

            log = pd.read_csv(gameemo.LOG_PATH)
            per_subj = log.groupby("subject")[["windows", "rejected"]].sum()
            per_subj["rejected_%"] = (100 * per_subj.rejected / per_subj.windows).round(1)
            print(per_subj.to_string())
            print("excluded subjects (>50% rejected):", gameemo.excluded_subjects())


if __name__ == "__main__":
    main()
