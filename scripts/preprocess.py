"""Build the .npz caches for both datasets (step 2 of the plan).

    python scripts/preprocess.py                 # both datasets, skip up-to-date caches
    python scripts/preprocess.py --dataset hinss --subjects 1 2
    python scripts/preprocess.py --overwrite

A cache is rebuilt automatically when the preprocessing settings in config.yaml
change (each file stores a fingerprint of the settings it was built with).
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
    print(f"data_root = {CFG['data_root']}  (local config: {CFG.get('_local_config', 'none')})")

    if args.dataset in ("hinss", "both"):
        subs = args.subjects or hinss.available_subjects()
        for s in subs:
            for ses in CFG["hinss"]["sessions"]:
                t = time.time()
                hinss.build_cache(s, ses, overwrite=args.overwrite)
                print(f"hinss sub-{s:02d} ses-{ses}: {time.time() - t:.1f}s", flush=True)
        d = hinss.load(subjects=subs[:1])
        print(f"check: {d.summary()}")

    if args.dataset in ("gameemo", "both"):
        files = gameemo.recording_files()
        subs = args.subjects or sorted(files)
        for s in subs:
            t = time.time()
            gameemo.update_log(gameemo.build_cache(s, files[s], overwrite=args.overwrite))
            print(f"gameemo S{s:02d}: {time.time() - t:.1f}s", flush=True)
        if gameemo.LOG_PATH.exists():
            import pandas as pd

            log = pd.read_csv(gameemo.LOG_PATH)
            per_subj = log.groupby("subject")[["windows", "rejected"]].sum()
            per_subj["rejected_%"] = (100 * per_subj.rejected / per_subj.windows).round(1)
            print(per_subj.to_string())
            print("excluded subjects (>50% rejected):", gameemo.excluded_subjects())
        d = gameemo.load(subjects=None)
        print(f"check: {d.summary()}")


if __name__ == "__main__":
    main()
