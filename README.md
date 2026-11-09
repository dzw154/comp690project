# eeg-ml: Phase 1-2 workload and emotion classifiers

Implements steps 1-5 of the *Phase 1-2 ML implementation plan* (plus the switches
for the step 6 robustness checks and a first version of the step 7 inference
wrapper) for two datasets:

* **Hinss 2021** (NEMAR nm000343): 3-class mental workload (easy / medium / difficult), 15 subjects x 2 sessions, 61 channels.
* **GAMEEMO** (Mendeley b3pn4kwpmn v3): binary valence (G1+G3 negative, G2+G4 positive) and the 4-class game benchmark, 28 subjects, 14 channels.

The raw datasets stay where they are (`D:\comp690\Project\hinss`, `...\GameEmo`) and are only read.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/preprocess.py        # builds cache/ (about 2.5 GB, under a minute)
```

`config.yaml` holds every path and parameter (data root, seed, filter settings, band
definitions, C grid, EEGNet hyperparameters, checkpoint fractions).

## Dataflow

```
raw files (read-only)                     cache/ (.npz)                       run
──────────────────────                    ─────────────                       ───
hinss/sourcedata/P??/S{1,2}/*.set  ──►  hinss/sub-XX_ses-Y_250hz.npz ─┐
  (149,61,500) per condition, V         hinss/sub-XX_ses-Y_128hz.npz ─┤
                                         X (447,61,t) uV, y, order     │
GAMEEMO (S??)/.../S??G?AllChannels.csv                                 ├─► load_data ─► build_inputs ─► folds ─► fit / predict ─► results/<run>.json
  1-45 Hz FIR, 50 Hz notch,        ──►  gameemo/sub-XX.npz           ─┘      │              │                         │
  2 s windows, reject p2p>150 uV         X (n,14,256) uV, game,               │              │                         └─► model_weights/<run>/fold_XX/
                                         valence, order                       │              ├ band power (bp_*)
                                         gameemo/rejection_log.csv            │              ├ raw windows (ts_lr, mdm, eegnet)
                                                                              │              ├ subject-calibrated z-score (optional)
                                                                              │              └ re-centering / EA (optional)
                                                                              └ 14-channel subset, 30 Hz low-pass (optional)
```

Everything that learns from labels (scalers, tangent-space reference, classifiers,
the C search) is fitted inside each fold. Steps outside the fold are either
per-window and label-free (band power, covariances, filtering) or per calibration
unit and label-free (subject-calibrated scaling, re-centering, Euclidean
alignment). The second group uses the test subject's unlabeled data, so every
result that uses it is flagged `calibration_assumption: true`.

## Running

```bash
# sanity check first: the dummy must land at chance
.venv/Scripts/python scripts/run.py --dataset hinss --model dummy --scheme cross_session
# a model / scheme / scaling combination
.venv/Scripts/python scripts/run.py --dataset hinss --model ts_lr --scheme loso --align
.venv/Scripts/python scripts/run.py --dataset gameemo --task valence --model bp_lr --scheme loso --scaling subject-calibrated
.venv/Scripts/python scripts/run.py --dataset gameemo --task valence --model eegnet --scheme loso
# summary table of everything in results/
.venv/Scripts/python scripts/results_table.py
# paired Wilcoxon over folds (e.g. with vs without re-centering)
.venv/Scripts/python scripts/compare.py results/hinss_ts_lr_loso_train-only.json results/hinss_ts_lr+rc_loso_train-only.json
# label-shuffle chance threshold for a classical model
.venv/Scripts/python scripts/run.py --dataset gameemo --model bp_lr --scheme loso --permutations 100
```

| Option | Values |
|---|---|
| `--model` | `dummy`, `bp_lr` (band power + logistic regression), `bp_lda` (shrinkage LDA), `ts_lr` (OAS covariance → tangent space → LR), `mdm`, `eegnet` |
| `--scheme` | `cross_session` (Hinss: per subject, S1→S2 and S2→S1, 30 folds), `loso` (leave one subject out) |
| `--scaling` | `train-only` (statistics from the training fold), `subject-calibrated` (each subject-session z-scored with its own data) |
| `--align` | Riemannian re-centering for `ts_lr`/`mdm`, Euclidean alignment for `eegnet` |
| `--channels14`, `--no-gamma` | step 6 ablations |
| `--subjects`, `--max-folds`, `--max-epochs`, `--tag` | smoke tests |

Tuning: under `loso`, `bp_lr` and `ts_lr` choose C from {0.001 … 100} with an inner
GroupKFold by subject on the training subjects only. Per-subject `cross_session`
models use C = 1. Cross-session EEGNet trains on all other subjects plus the
target's other session (the plan's fix for too few windows per session).

Each `results/<run>.json` holds per-fold accuracy, balanced accuracy, macro
precision/recall/F1, confusion matrix, predicted probabilities, inference time per
window, mean ± SD across folds, and (GAMEEMO) recording-level majority-vote scores.

## Checkpoints

Only **EEGNet** trains iteratively, so only EEGNet writes training checkpoints:

| File | When | Contents |
|---|---|---|
| `ckpt_025.pt`, `ckpt_050.pt`, `ckpt_075.pt` | after epoch 25, 50, 75 of `max_epochs` = 100 | weights, optimizer state, epoch, early-stopping state (best loss, best weights, patience counter), loss history, python/numpy/torch/DataLoader RNG states, hyperparameters, train-only scaler, run config and fold |
| `final.pt` | when training stops | best-validation weights + the same metadata |

* **Resume**: re-run the same command. Finished folds are read back from the
  results JSON; an unfinished fold restarts from its latest checkpoint.
  `tests/test_checkpoint_resume.py` checks that resuming from 50% gives exactly the
  same weights as an uninterrupted run.
* **Evaluate any checkpoint**: `scripts/eval_checkpoint.py model_weights/<run>/fold_S01/ckpt_050.pt`.
* If early stopping ends training before 50% or 75% of `max_epochs`, the later
  checkpoints are not written (there is no later training state to save).

**Excluded from checkpointing** (each is fitted in a single call and saved once to
`model.joblib` per fold): `dummy`, `bp_lr` and `ts_lr` (scikit-learn logistic
regression, lbfgs solver, including the C grid search), `bp_lda`, and `mdm`.

## Layout

```
config.yaml           all paths and parameters
src/config.py         config loader, seeding
src/data/             hinss.py, gameemo.py (loaders + caches), common.py (EEGData)
src/features.py       Welch band power, alpha asymmetry, OAS covariances
src/transforms.py     channel scaler, subject-calibrated z-score, re-centering, EA, low-pass
src/models/           classical.py (scikit-learn/pyRiemann), eegnet.py (PyTorch trainer)
src/checkpoint.py     checkpoint format, save/load, RNG capture
src/pipeline.py       run config → inputs, folds, estimators
src/evaluate.py       harness and permutation test
src/metrics.py        fold metrics, summaries, recording-level vote
src/inference.py      step 7 draft: StatePredictor with EMA smoothing + threshold
scripts/              preprocess, run, eval_checkpoint, compare, results_table
tests/                checkpoint resume test
cache/ model_weights/ results/   generated (cache and weights are git-ignored)
```
