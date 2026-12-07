"""Run one model under one evaluation scheme.

Examples
    python scripts/run.py --dataset hinss --model dummy --scheme cross_session
    python scripts/run.py --dataset hinss --model ts_lr --scheme loso --align
    python scripts/run.py --dataset gameemo --task valence --model bp_lr --scheme loso \
        --scaling subject-calibrated
    python scripts/run.py --dataset gameemo --task valence --model eegnet --scheme loso

    python scripts/run.py --dataset hinss --task workload_high --model bp_svm --scheme loso
    python scripts/run.py --dataset gameemo --task arousal --model shallow --scheme loso --calibrate --seed 1

Re-running the same command resumes: finished folds are read back from
results/<run>.json and an unfinished fold resumes from its latest 25/50/75%
checkpoint. If config.yaml or the code's settings changed since, the run refuses to
mix old and new outputs; --fresh deletes that run's results file and
model_weights/<run>/ and starts over.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG  # noqa: E402
from src.evaluate import permutation_test, run  # noqa: E402
from src.pipeline import DEFAULT_TASK, MODELS, SCALINGS, SCHEMES, TASKS, RunConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["hinss", "gameemo"])
    ap.add_argument("--task", default=None, choices=sorted({t for v in TASKS.values() for t in v}),
                    help="hinss: workload (default) | workload_high; gameemo: valence (default) | arousal | game")
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--scheme", required=True, choices=SCHEMES)
    ap.add_argument("--scaling", default="train-only", choices=SCALINGS)
    ap.add_argument("--align", action="store_true", help="re-centering (ts_lr/mdm) or EA (eegnet/shallow)")
    ap.add_argument("--calibrate", action="store_true",
                    help="probability calibration on held-out training subjects (bp_lda, bp_rf, mdm, eegnet, shallow)")
    ap.add_argument("--seed", type=int, default=CFG["seed"], help="random seed (run name gets _seedN)")
    ap.add_argument("--channels14", action="store_true", help="Hinss: 14-channel subset")
    ap.add_argument("--no-gamma", action="store_true", help="GAMEEMO: drop 30-45 Hz")
    ap.add_argument("--subjects", type=int, nargs="*", help="restrict to these subjects")
    ap.add_argument("--max-folds", type=int)
    ap.add_argument("--max-epochs", type=int, help="override eegnet/shallow max_epochs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fresh", action="store_true",
                    help="delete this run's results file and model_weights/<run>/ and start over")
    ap.add_argument("--no-save-models", action="store_true")
    ap.add_argument("--permutations", type=int, default=0,
                    help="after the run, N label-shuffle permutations (classical models)")
    a = ap.parse_args()

    task = a.task or DEFAULT_TASK[a.dataset]
    cfg = RunConfig(dataset=a.dataset, model=a.model, scheme=a.scheme, scaling=a.scaling, task=task,
                    align=a.align, calibrate=a.calibrate, seed=a.seed, channels14=a.channels14, no_gamma=a.no_gamma, subjects=a.subjects,
                    max_folds=a.max_folds, max_epochs=a.max_epochs, tag=a.tag)
    res = run(cfg, save_models=not a.no_save_models, fresh=a.fresh)
    if a.permutations:
        obs = res["summary"]["balanced_accuracy"]["mean"]
        perm = permutation_test(cfg, a.permutations, observed=obs)
        path = CFG["results_dir"] / f"{cfg.name}_permutation.json"
        path.write_text(json.dumps(perm))
        res_path = CFG["results_dir"] / f"{cfg.name}.json"  # keep the threshold next to the run's metrics
        r = json.loads(res_path.read_text())
        r["permutation"] = {k: perm[k] for k in ("n_permutations", "scheme", "threshold_95", "p_value")}
        res_path.write_text(json.dumps(r))
        print(f"permutation threshold (95th pct) {perm['threshold_95']:.3f}, p = {perm['p_value']:.4f} -> {path}")


if __name__ == "__main__":
    main()
