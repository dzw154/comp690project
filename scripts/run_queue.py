"""Run a list of scripts/run.py jobs in order under a total time budget.

When the budget runs out, the current job is stopped. Every job is resumable
(finished folds are kept; EEGNet/LR resume from their latest checkpoint), so
re-running the same queue continues where it stopped. Works the same on macOS
and Windows (it calls the current Python interpreter).

    python scripts/run_queue.py --preset smoke                 # ~5 min: is everything wired up?
    python scripts/run_queue.py --preset classical --hours 6   # classical baselines, all 4 tasks
    python scripts/run_queue.py --preset deep --hours 8        # EEGNet + ShallowNet, all 4 tasks
    python scripts/run_queue.py --preset seeds --hours 6       # extra seeds for the deep models
    python scripts/run_queue.py --preset classical --list      # print the jobs only
    python scripts/run_queue.py --hours 3 --job "--dataset hinss --model ts_lr --scheme loso" --job "..."
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TASKS = [("hinss", "workload"), ("hinss", "workload_high"), ("gameemo", "valence"), ("gameemo", "arousal")]


def _grid(models: list[str], extra: str = "") -> list[str]:
    return [f"--dataset {d} --task {t} --scheme loso {m} {extra}".strip() for d, t in TASKS for m in models]


PRESETS = {
    "smoke": [
        "--dataset gameemo --task valence --model dummy --scheme loso --subjects 1 2 3 4 5 6 --tag smoke",
        "--dataset gameemo --task valence --model bp_lr --scheme loso --subjects 1 2 3 4 5 6 --max-folds 2 --tag smoke",
        "--dataset gameemo --task arousal --model bp_svm --scheme loso --subjects 1 2 3 4 5 6 --max-folds 2 --tag smoke",
        "--dataset hinss --task workload --model ts_lr --scheme loso --subjects 1 2 3 4 --max-folds 1 --tag smoke",
        "--dataset hinss --task workload_high --model bp_rf --scheme loso --subjects 1 2 3 4 --max-folds 1 --tag smoke",
        "--dataset gameemo --task valence --model eegnet --scheme loso --subjects 1 2 3 4 5 6 7 --max-folds 1 "
        "--max-epochs 3 --calibrate --tag smoke",
        "--dataset hinss --task workload --model shallow --scheme loso --subjects 1 2 3 4 5 6 7 --max-folds 1 "
        "--max-epochs 2 --tag smoke",
    ],
    # fast to slow: the dummy first (must sit exactly at chance), then the classical baselines
    "classical": _grid(["--model dummy", "--model bp_lr", "--model bp_lda", "--model bp_rf", "--model bp_svm",
                        "--model ts_lr --align", "--model ts_lr", "--model mdm --align"]),
    "deep": _grid(["--model eegnet --calibrate", "--model shallow --calibrate",
                   "--model eegnet --align --calibrate"]),
    "seeds": [j for s in (1, 2) for j in _grid(["--model eegnet --calibrate", "--model shallow --calibrate"],
                                               f"--seed {s}")],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--job", action="append", default=[], help="arguments for scripts/run.py")
    ap.add_argument("--list", action="store_true", help="print the jobs and exit")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--wait-for", help="FILE:TEXT; start only once TEXT appears in FILE")
    a = ap.parse_args()
    jobs = (PRESETS[a.preset] if a.preset else []) + a.job
    if not jobs:
        ap.error("give --preset and/or --job")
    if a.list:
        print("\n".join(f"python scripts/run.py {j}" for j in jobs))
        return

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
    failed = []
    for job in jobs:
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
            if p.returncode:
                failed.append(job)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            print(f"=== stopped at the time budget after {(time.time() - t0) / 60:.1f} min; "
                  f"re-run to resume: {job}", flush=True)
    if failed:
        print("\nFAILED jobs:\n  " + "\n  ".join(failed), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
