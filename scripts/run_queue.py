"""Run a list of scripts/run.py jobs in order under a total time budget.

When the budget runs out, the current job is stopped. Every job is resumable
(finished folds are kept; EEGNet/LR resume from their latest checkpoint), so
re-running the same queue continues where it stopped.

    python scripts/run_queue.py --hours 3 --wait-for results/baseline_log.txt:gameemo-valence_mdm+rc \
        --job "--dataset hinss --model ts_lr --scheme loso" --job "..."
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, required=True)
    ap.add_argument("--job", action="append", required=True, help="arguments for scripts/run.py")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--wait-for", help="FILE:TEXT; start only once TEXT appears in FILE")
    a = ap.parse_args()

    if a.wait_for:
        f, text = a.wait_for.split(":", 1)
        print(f"waiting for '{text}' in {f}", flush=True)
        def ready() -> bool:  # a summary line for the run, e.g. "[<run>] balanced accuracy ..."
            if not Path(f).exists():
                return False
            return any(text in ln and "balanced accuracy" in ln
                       for ln in Path(f).read_text(errors="ignore").splitlines())

        while not ready():
            time.sleep(20)

    deadline = time.time() + a.hours * 3600
    for job in a.job:
        left = deadline - time.time()
        if left <= 0:
            print(f"budget used up; not started: {job}", flush=True)
            continue
        print(f"=== {job}  ({left / 60:.0f} min left)", flush=True)
        t0 = time.time()
        p = subprocess.Popen([a.python, str(ROOT / "scripts" / "run.py"), *shlex.split(job)], cwd=ROOT)
        try:
            p.wait(timeout=left)
            print(f"=== done in {(time.time() - t0) / 60:.1f} min (exit {p.returncode})", flush=True)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            print(f"=== stopped at the time budget after {(time.time() - t0) / 60:.1f} min; "
                  f"re-run to resume: {job}", flush=True)


if __name__ == "__main__":
    main()
