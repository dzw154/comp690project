# Repo guide: where things are and how to run them

This guide is the short "how do I use this" companion to [README.md](README.md),
which has the full design notes (dataflow, checkpoint format, evaluation choices).

## 1. Map of the repo

```
eeg-ml/
├── config.yaml              ← every path and parameter (data root, seed, filters, bands, C grid, EEGNet, checkpoints)
├── requirements.txt         ← CPU environment (.venv)
├── requirements-rocm.txt    ← AMD GPU environment (.venv-rocm), with install steps
├── README.md                ← design notes
├── GUIDE.md                 ← this file
│
├── src/                     ← library code (imported by the scripts)
│   ├── config.py            ← loads config.yaml, seeds python/numpy/torch
│   ├── data/
│   │   ├── hinss.py         ← Hinss 2021 workload loader + cache builder
│   │   ├── gameemo.py       ← GAMEEMO loader: filter, window, reject artifacts, cache
│   │   └── common.py        ← EEGData container shared by both datasets
│   ├── features.py          ← band power (Welch), alpha asymmetry, OAS covariances
│   ├── transforms.py        ← scalers, subject calibration, Riemannian re-centering, Euclidean alignment
│   ├── models/
│   │   ├── classical.py     ← dummy, band power + LR/LDA, tangent space + LR, MDM
│   │   ├── incremental.py   ← epoch-trained logistic regression with 25/50/75% checkpoints
│   │   └── eegnet.py        ← EEGNet trainer (GPU/CPU), early stopping, checkpoints
│   ├── checkpoint.py        ← checkpoint file names, save/load, RNG capture
│   ├── pipeline.py          ← turns a run config into inputs, folds and a model
│   ├── evaluate.py          ← evaluation harness + permutation test
│   ├── metrics.py           ← fold metrics, summaries, recording-level vote
│   └── inference.py         ← StatePredictor for phase 3 (EMA smoothing + threshold)
│
├── scripts/                 ← command-line entry points (run from the repo root)
│   ├── preprocess.py        ← build cache/ from the raw datasets
│   ├── run.py               ← train + evaluate one model under one scheme
│   ├── run_queue.py         ← run several run.py jobs under a time budget
│   ├── eval_checkpoint.py   ← score saved checkpoints (25/50/75%/final) side by side
│   ├── compare.py           ← paired Wilcoxon test between two runs
│   └── results_table.py     ← markdown table of every finished run
│
├── tests/test_checkpoint_resume.py  ← checks checkpoints are written and resume exactly
├── notebooks/               ← exploration (empty for now)
│
├── cache/                   ← generated .npz caches             (git-ignored)
├── model_weights/           ← generated models and checkpoints  (git-ignored; see its README)
└── results/                 ← generated metrics JSON and logs   (git-ignored)
```

The raw datasets are **not** in the repo. `config.yaml` points at them
(`data_root: D:/comp690/Project`, expecting `hinss/` and `GameEmo/` inside). They are only read.

## 2. One-time setup

CPU environment (works everywhere):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

GPU environment (optional, AMD Radeon RX 9060 XT on Windows): follow the comments at
the top of `requirements-rocm.txt`. It needs the "Adrenalin Edition for ROCm 10.1"
driver. EEGNet then uses the GPU automatically (`eegnet.device: auto` in `config.yaml`).

Build the caches once (about a minute, ~2.5 GB in `cache/`):

```bash
.venv/Scripts/python scripts/preprocess.py
```

If the datasets live somewhere else, change `data_root` in `config.yaml` first.

## 3. Running experiments

Every run is one model under one evaluation scheme:

```bash
.venv/Scripts/python scripts/run.py --dataset <hinss|gameemo> --model <model> --scheme <cross_session|loso> [options]
```

| Model | What it is | Trains in epochs (checkpoints)? |
|---|---|---|
| `dummy` | predicts the most frequent class (chance check) | no |
| `bp_lr` | band power → logistic regression | yes |
| `bp_lda` | band power → shrinkage LDA | no (closed form) |
| `ts_lr` | covariance → tangent space → logistic regression | yes |
| `mdm` | covariance → minimum distance to mean | no (closed form) |
| `eegnet` | EEGNet (deep learning) | yes |

| Option | Meaning |
|---|---|
| `--task valence` / `--task game` | GAMEEMO target (default valence) |
| `--scaling subject-calibrated` | z-score each subject-session with its own data (calibration assumption) |
| `--align` | re-centering (`ts_lr`, `mdm`) or Euclidean alignment (`eegnet`) |
| `--channels14` | Hinss with the 14 GAMEEMO channels only |
| `--no-gamma` | GAMEEMO without 30-45 Hz |
| `--subjects 1 2 3 --max-folds 1 --max-epochs 4 --tag smoke` | quick smoke test |
| `--permutations 100` | label-shuffle chance threshold after the run |

Examples:

```bash
.venv/Scripts/python scripts/run.py --dataset hinss --model dummy --scheme cross_session
.venv/Scripts/python scripts/run.py --dataset hinss --model ts_lr --scheme loso --align
.venv/Scripts/python scripts/run.py --dataset gameemo --task valence --model bp_lr --scheme loso
.venv-rocm/Scripts/python scripts/run.py --dataset gameemo --task valence --model eegnet --scheme loso
```

Several runs under a time budget (stops the current job when time is up):

```bash
.venv-rocm/Scripts/python scripts/run_queue.py --hours 3 \
    --job "--dataset gameemo --task valence --model eegnet --scheme loso" \
    --job "--dataset hinss --model eegnet --scheme cross_session"
```

## 4. Where the outputs go

* `results/<run>.json`: per-fold metrics (accuracy, balanced accuracy, macro
  precision/recall/F1, confusion matrix), predicted probabilities, inference time, and
  the mean ± SD across folds. `<run>` is e.g. `hinss_ts_lr+rc_loso_train-only`.
* `model_weights/<run>/fold_<id>/`: `<Model>_checkpoint_25%`, `_50%`, `_75%` and
  `<Model>_final` (`.pt` for EEGNet, `.joblib` for the scikit-learn models).

Summaries and comparisons:

```bash
.venv/Scripts/python scripts/results_table.py
.venv/Scripts/python scripts/compare.py results/hinss_ts_lr_loso_train-only.json results/hinss_ts_lr+rc_loso_train-only.json
.venv/Scripts/python scripts/eval_checkpoint.py model_weights/<run>/fold_S01/*
```

## 5. Stopping and resuming

Re-run the exact same command. Finished folds are read back from `results/<run>.json`,
and an unfinished fold restarts from its latest `<Model>_checkpoint_<p>%` file. Use
`--fresh` to recompute the folds; delete `model_weights/<run>/` to retrain from scratch.

## 6. Tests

```bash
.venv/Scripts/python tests/test_checkpoint_resume.py
```
