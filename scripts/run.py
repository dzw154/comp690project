"""Run one model under one evaluation scheme.

Examples
    python scripts/run.py --dataset hinss --model dummy --scheme cross_session
    python scripts/run.py --dataset hinss --model ts_lr --scheme loso --align
    python scripts/run.py --dataset gameemo --task valence --model bp_lr --scheme loso \
        --scaling subject-calibrated
    python scripts/run.py --dataset gameemo --task valence --model eegnet --scheme loso

Re-running the same command resumes: finished folds are read back from
results/<run>.json and an unfinished EEGNet fold resumes from its latest
25/50/75% checkpoint. Use --fresh to start over (it does not delete checkpoints;
delete model_weights/<run>/ for a full restart).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG  # noqa: E402
from src.evaluate import permutation_test, run  # noqa: E402
from src.pipeline import MODELS, SCALINGS, SCHEMES, RunConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["hinss", "gameemo"])
    ap.add_argument("--task", default=None, help="gameemo: valence (default) | game")
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--scheme", required=True, choices=SCHEMES)
    ap.add_argument("--scaling", default="train-only", choices=SCALINGS)
    ap.add_argument("--align", action="store_true", help="re-centering (ts_lr/mdm) or EA (eegnet)")
    ap.add_argument("--channels14", action="store_true", help="Hinss: 14-channel subset")
    ap.add_argument("--no-gamma", action="store_true", help="GAMEEMO: drop 30-45 Hz")
    ap.add_argument("--subjects", type=int, nargs="*", help="restrict to these subjects")
    ap.add_argument("--max-folds", type=int)
    ap.add_argument("--max-epochs", type=int, help="override EEGNet max_epochs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fresh", action="store_true", help="ignore finished folds in the results file")
    ap.add_argument("--no-save-models", action="store_true")
    ap.add_argument("--permutations", type=int, default=0,
                    help="after the run, N label-shuffle permutations (classical models)")
    a = ap.parse_args()

    task = a.task or ("valence" if a.dataset == "gameemo" else "workload")
    cfg = RunConfig(dataset=a.dataset, model=a.model, scheme=a.scheme, scaling=a.scaling, task=task,
                    align=a.align, channels14=a.channels14, no_gamma=a.no_gamma, subjects=a.subjects,
                    max_folds=a.max_folds, max_epochs=a.max_epochs, tag=a.tag)
    res = run(cfg, save_models=not a.no_save_models, fresh=a.fresh)
    if a.permutations:
        obs = res["summary"]["balanced_accuracy"]["mean"]
        perm = permutation_test(cfg, a.permutations, observed=obs)
        path = CFG["results_dir"] / f"{cfg.name}_permutation.json"
        path.write_text(json.dumps(perm))
        print(f"permutation threshold (95th pct) {perm['threshold_95']:.3f}, p = {perm['p_value']:.4f} -> {path}")


if __name__ == "__main__":
    main()
