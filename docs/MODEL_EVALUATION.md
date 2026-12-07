# Model training and evaluation: setup, runs, and what to report

This is the step-by-step for reproducing the workload (Hinss) and emotion (GAMEEMO)
model results on macOS or Windows, and the checklist of metrics that go into the
technical report.

## 1. Install (once per machine)

Python 3.14 (what `requirements.txt` was tested with; 3.12+ should also work).

**macOS (Apple silicon or Intel)**

```bash
cd comp690project
python3 -m venv .venv               # or: uv venv --python 3.14 .venv
.venv/bin/python -m pip install -r requirements.txt
```

**Windows (PowerShell or cmd)**

```bat
cd comp690project
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Below, `PY` means `.venv/bin/python` on macOS and `.venv\Scripts\python` on Windows.

## 2. Point the code at your copy of the datasets

The datasets are not in git. Each person tells the code where theirs are:

```bash
cp config.local.example.yaml config.local.yaml      # Windows: copy config.local.example.yaml config.local.yaml
```

Edit `config.local.yaml` (git-ignored) so that

* `data_root` + `hinss.subdir` is the folder holding `P01 … P15` (Hinss `sourcedata`), and
* `data_root` + `gameemo.subdir` is the folder holding `(S01) … (S28)`.

Relative paths are resolved from the repo root; forward slashes work on Windows.
Examples for both layouts are in the example file. `EEG_DATA_ROOT=/some/path` overrides
`data_root` for one shell.

## 3. Build the caches and run the tests

```bash
PY scripts/preprocess.py          # ~2-5 min; ~3 GB in cache/; prints rejected windows per GAMEEMO subject
PY tests/test_pipeline.py          # fixes: dataset guard, 2 s windows, permutation, calibration, inference
PY tests/test_checkpoint_resume.py # checkpoints resume bit-for-bit
PY scripts/run_queue.py --preset smoke   # ~5 min: every model type runs end to end on a few subjects
```

Expected from `preprocess.py`: Hinss `X(1341, 61, 500) @ 250 Hz` for one subject,
GAMEEMO `X(…, 14, 256) @ 128 Hz` with 20 subjects kept (8 excluded for >50% rejected windows).

Caches rebuild automatically when preprocessing settings in `config.yaml` change, and a run
refuses to resume from results/weights produced under different settings (use `--fresh`).

## 4. Run the experiments

All headline numbers are **leave-one-subject-out (LOSO)**: every fold tests on one
subject the model never saw; tuning, calibration and early stopping use training subjects only.

| Preset | What | Rough time (M3 Pro CPU) |
|---|---|---|
| `classical` | dummy, bp_lr, bp_lda, bp_rf, bp_svm, ts_lr (+re-centering), mdm+rc × 4 tasks | several hours (ts_lr on Hinss is the slow part) |
| `deep` | EEGNet, ShallowNet, EEGNet+EA, all calibrated × 4 tasks | several hours; much faster on a CUDA/ROCm GPU |
| `seeds` | EEGNet and ShallowNet with seeds 1 and 2 (seed 42 is in `deep`) | as `deep` × 2 / 3 |

```bash
PY scripts/run_queue.py --preset classical --hours 8
PY scripts/run_queue.py --preset deep --hours 10
PY scripts/run_queue.py --preset seeds --hours 10
PY scripts/run_queue.py --preset classical --list    # see the exact run.py commands
```

Stopping is safe: re-run the same command and it continues at the next unfinished fold.
Split the presets across teammates' machines and copy the `results/*.json` files together
(they are self-contained).

Tasks: `hinss/workload` (easy/medium/difficult), `hinss/workload_high` (difficult vs rest,
what the joint-state rule uses), `gameemo/valence` (G1+G3 vs G2+G4), `gameemo/arousal`
(G1+G2 vs G3+G4).

### Permutation test for the chosen models

Once you pick the final model per task, get its empirical chance level (labels shuffled
per recording, 100× the whole LOSO loop; fast models only, e.g. bp_lr/bp_lda/ts_lr):

```bash
PY scripts/run.py --dataset hinss --task workload --model bp_lr --scheme loso --permutations 100
```

The threshold is stored in the run's results JSON and shows in the table.

## 5. Read the results

```bash
PY scripts/results_table.py                       # one row per run (headline numbers)
PY scripts/results_table.py --filter gameemo-valence --csv results/valence.csv
PY scripts/report.py results/<run>.json --plot    # full report + confusion matrix + reliability diagram
PY scripts/compare.py results/<A>.json results/<B>.json   # paired Wilcoxon over subjects
PY scripts/make_report.py                         # docs/model_results.md: all tasks, best model per task
```

Written analysis of the current results (which model, why, what it showed): [MODEL_REPORT.md](MODEL_REPORT.md).

End-to-end system evaluation (false triggers, trigger precision/recall, latency, webhook): `PY scripts/eval_e2e.py --gates 0.55 0.6 0.7`; it prints the result tables and writes `results/e2e_eval.json`.

## 6. What to report for each model (per dataset, per task)

**Setup (once per dataset):** subjects used (and excluded, with reason), windows per class,
2 s windows / 2 s hop, preprocessing, label mapping, split = LOSO.

**Per model** (all are in `report.py`):

| Metric | Why it is in the report |
|---|---|
| **Balanced accuracy, mean ± SD over held-out subjects** (headline) | Robust to uneven classes; one number per unseen person |
| Worst-subject balanced accuracy | Shows how bad it gets for an unlucky user |
| Accuracy | Asked for in the proposal; read it next to balanced accuracy |
| Macro precision, recall, **F1** + **per-class recall** | Catches a model that ignores a class (e.g. never predicts "medium") |
| **Confusion matrix** (pooled, row-normalized) | Which classes get confused |
| Chance level (dummy) and **permutation 95th percentile** | Shows the result is real, not chance |
| High-workload **precision / recall** (Hinss) | Precision → false triggers, recall → missed overload in the joint-state rule |
| **ECE** (+ Brier, log loss) and the reliability diagram | Fusion gates on confidence, so probabilities must mean what they say |
| Accuracy vs coverage at p ≥ 0.6 / 0.7 / 0.8 | What the confidence gate keeps and how accurate that part is |
| Recording-level balanced accuracy (GAMEEMO) | Majority vote over a game, closer to the 30 s persistence rule |
| Inference ms/window | Feeds the end-to-end latency budget |
| Paired Wilcoxon p between the main candidates | Says whether "A beats B" is more than noise |

Deep models: report mean ± SD across 3 seeds (42, 1, 2) as well as across subjects.

Do **not** report a joint (workload × emotion) accuracy: the two datasets have different
people, so there is no ground truth for it.

## 7. Targets (rough, set from the midterm runs)

| Task (LOSO) | Chance | Midterm best | MVP floor | Target |
|---|---|---|---|---|
| Hinss workload, 3-class, balanced acc. | 0.33 | 0.548 (ts_lr+rc) | ≥ 0.50 and > permutation threshold | 0.55–0.60 |
| Hinss workload_high, balanced acc. | 0.50 | new | ≥ 0.65 | 0.70–0.75 |
| GAMEEMO valence, balanced acc. | 0.50 | 0.697 ± 0.166 (EEGNet) | ≥ 0.60 | ≥ 0.65 with SD ≤ 0.12 |
| GAMEEMO arousal, balanced acc. | 0.50 | new | ≥ 0.58 | 0.62–0.68 |

Plus for every chosen model: macro F1 within ~0.03 of balanced accuracy, no class recall
below 0.35 (3-class) / 0.5 (binary), ECE ≤ 0.10.
