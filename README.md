# Neuroadaptive Productivity Assistant

An event-driven assistant that estimates **cognitive workload** and **emotional valence** from EEG,
combines them into a joint state, and adapts the workflow: **focus mode** for sustained high
workload with positive mood, a **break suggestion** for sustained high workload with negative mood.
It runs on prerecorded EEG (no headset needed) and shows everything in a live dashboard.

```
Recorded EEG ─► 2 s windows ─► one model per dataset ─► backend: gate → joint state → 30 s persistence → action ─► dashboard
 Hinss (workload)                bp_lr (high vs not-high)        (FastAPI, server-sent events)                   (Next.js)
 GAMEEMO (emotion)               EEGNet (positive vs negative)
```

The two datasets are processed and modeled **separately**; only their predictions are combined.
They come from different people, so the joint state in a replay is **simulated**.

## Results (leave-one-subject-out: every model is tested on people it never saw)

| Task | Chance | Model | Balanced accuracy | Subjects above chance |
|---|---|---|---|---|
| Workload, high vs not-high (Hinss MATB-II) | 0.50 | Band power + logistic regression | 0.670 ± 0.057 | 15 / 15 |
| Workload, 3 levels | 0.33 | Band power + logistic regression | 0.512 ± 0.066 | 15 / 15 |
| Emotion, valence (GAMEEMO) | 0.50 | EEGNet, calibrated | 0.695 ± 0.154 | 18 / 20 |
| Emotion, arousal | 0.50 | EEGNet, calibrated | 0.669 ± 0.197 | 16 / 20 |

End to end (30 generated replay scenarios, default confidence gate 0.70): 0.57 false triggers
per hour, trigger precision 0.80, recall 0.13; processing 1.5 ms p95 per 2 s interval.
Details: [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md).

## Repository layout

| Path | What |
|---|---|
| `src/` | ML library: dataset loaders (`data/`), features, models (`models/`), evaluation, `inference.py` |
| `scripts/` | Command-line tools: `preprocess`, `run`, `run_queue`, `results_table`, `report`, `make_report`, `compare`, `eval_checkpoint`, `eval_e2e` |
| `backend/` | FastAPI replay service: policy engine, model selection, scenarios ([backend/README.md](backend/README.md)) |
| `frontend/` | Next.js dashboard, mock and EEG replay modes ([frontend/README.md](frontend/README.md)) |
| `tests/` | `test_pipeline.py`, `test_backend.py`, `test_checkpoint_resume.py` |
| `config.yaml` | All parameters (window cadence, label maps, features, model settings) |
| `config.local.example.yaml` | Template for your machine's dataset paths |
| `docs/` | Design, dashboard user flow, data model contract, model evaluation guide and report |

Generated and git-ignored: `cache/` (~2.5 GB), `model_weights/` (fold models), `results/` (metrics JSON).

## Setup

Requirements: Python 3.14 (3.12+ should work), Node 24, and the two datasets on disk
([Hinss 2021](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Hinss2021.html),
[GAMEEMO](https://data.mendeley.com/datasets/b3pn4kwpmn/3); not included in this repo).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r backend/requirements.txt
cp config.local.example.yaml config.local.yaml     # then set the dataset paths in it
.venv/bin/python scripts/preprocess.py             # builds cache/ (a few minutes)
```

On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`.

## Train the two demo models

```bash
.venv/bin/python scripts/run.py --dataset hinss --task workload_high --model bp_lr --scheme loso      # ~2 min, CPU
.venv/bin/python scripts/run.py --dataset gameemo --task valence --model eegnet --calibrate --scheme loso
```

EEGNet takes about 10 minutes on a GPU (CUDA, ROCm, or Apple silicon with
`eegnet: {device: mps}` in `config.local.yaml`) and much longer on CPU.
All models, tasks and options: [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md).

## Run the demo

Terminal 1, backend (repo root):

```bash
.venv/bin/python -m uvicorn backend.main:app --port 8000
```

Check http://localhost:8000/api/v1/health: it lists the workload and emotion runs it loaded.

Terminal 2, dashboard:

```bash
cd frontend
npm ci
npm run dev
```

Open http://localhost:3000, choose **EEG replay** and the scenario **Focus, then overload (trained models)**.
Focus mode turns on around 80 s and a break is suggested around 160 s of scenario time.
**Mock demo** mode runs in the browser without the backend.

## Evaluate

```bash
.venv/bin/python scripts/results_table.py                    # one row per finished run
.venv/bin/python scripts/make_report.py                      # docs/model_results.md: all tasks, subject-level statistics
.venv/bin/python scripts/eval_e2e.py --gates 0.55 0.6 0.7    # false triggers, trigger precision/recall, latency, webhook
```

Tests:

```bash
.venv/bin/python tests/test_pipeline.py
.venv/bin/python tests/test_backend.py
.venv/bin/python tests/test_checkpoint_resume.py
```

## Documentation

- [Data model contract](docs/Data%20Model%20Contract.md): record shapes, labels, window cadence and API (source of truth)
- [System design](docs/design.md) and [dashboard user flow](docs/dashboard-user-flow.md)
- [Model evaluation guide](docs/MODEL_EVALUATION.md), [model report](docs/MODEL_REPORT.md), [generated result tables](docs/model_results.md)

## Limitations

- Workload and emotion come from different participants, so the joint state is simulated, not measured.
- Emotion labels are game-based (G1 boring + G3 horror negative, G2 calm + G4 funny positive), not per-participant ratings.
- GAMEEMO preprocessing uses offline (non-causal) filters, so replay is not a real-time pipeline.
