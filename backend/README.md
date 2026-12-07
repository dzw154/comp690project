# Backend: EEG replay API (MVP)

FastAPI service behind the dashboard's **EEG replay** mode. It replays prerecorded
Hinss (workload) and GAMEEMO (valence) windows through the trained LOSO fold models,
interprets the joint state, and triggers in-app actions: **focus mode** for sustained
high workload with positive valence, and a **"Need a break?" suggestion** (with a concrete
activity such as "Go for a 5-minute walk.") for sustained high workload with negative
valence. It implements the endpoints and event payloads of the
[Data Model Contract](../docs/Data%20Model%20Contract.md).

MVP scope: one process, sessions in memory (gone on restart), no database, queue or Docker.

## Run

From the repo root (the caches in `cache/` and the fold models in `model_weights/` must exist):

```bash
uv pip install --python .venv/bin/python -r backend/requirements.txt   # or: .venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python -m uvicorn backend.main:app --port 8000
```

Then the dashboard:

```bash
cd frontend && npm run dev       # http://localhost:3000 → Data mode "EEG replay"
```

The frontend calls `http://localhost:8000/api/v1` by default (`NEXT_PUBLIC_API_BASE`).
The browser asks once for notification permission when you click **Start replay**; if
allowed, a break suggestion also shows as a system notification. The in-app toast always shows.

Tests: `.venv/bin/python tests/test_backend.py`

## Flow per 2 s interval

```
scenario manifest ──► window from cache (by subject / segment / scenario time)
   │                      └ rejected in preprocessing → quality "invalid"
   ▼
fold model of THAT subject (trained without them) → class scores → EMA smoothing (alpha 0.3)
   ▼
confidence gate → label or "unknown"   ──►  prediction.created
   ▼
stale-input bridge (last valid label for ≤ 2 intervals) → candidate joint state
   ▼
persistence (30 s to enter focus/overload, 10 s otherwise) → confirmed state ──► joint_state.updated
   ▼
gates: paused, automation off, category disabled, manual override, cooldown (5 min), already active
   ▼
decision.created ──► action.updated (pending → running → succeeded, expires after 2–3 min)
```

The policy is a Python port of the Mock demo engine (`frontend/src/lib/mock/engine.ts`),
so both modes behave the same. One addition: the policy's `stale_limit_intervals` is now
applied. Without it, a single rejected GAMEEMO window (5–10% of windows) reset the 30 s
persistence and no state could ever be confirmed.

## Scenarios (`backend/scenarios/*.json`)

| Scenario | Predictor | Gate | What it shows |
|---|---|---|---|
| `replay-focus-then-overload` | trained models | 0.70 | Easy MATB with positive valence (ordinary work), then difficult MATB (focus mode at ~80 s), then a negative game (break suggestion at ~160 s) |
| `replay-negative-light-work` | trained models | 0.70 | Negative valence with light workload: no break on valence alone |
| `stub-focus-then-overload` | stub (true label + noise) | 0.70 | Policy check with the contract's timing: focus ~50 s, break ~90 s |

Add a scenario by dropping a JSON file in `backend/scenarios/` and restarting. Track
segments: Hinss `easy` / `medium` / `diff` (+ `session` 1 or 2), GAMEEMO `G1`–`G4`.

**Model choice.** For each task the service uses the complete LOSO run with saved fold models,
preferring the binary high-workload task for workload (`NEUROASSIST_WORKLOAD_TASK`, default
`workload_high`; falls back to the 3-class `workload` runs), then the best mean balanced
accuracy; `/api/v1/health` shows which. With the results of Dec 7, 2026 that is
`hinss-workload_high_bp_lr_loso_train-only` (workload high vs not-high, 0.670; labels
`not_high` / `high`, contract v0.3) and
`gameemo-valence_eegnet+cal_loso_train-only_mps` (valence, 0.695; temperature-calibrated, so its
`confidence_type` is `calibrated_probability`). Both trained-model scenarios still match their
expected actions with either valence model (EEGNet or `bp_svm`). It picks again only at
startup. Override with `NEUROASSIST_WORKLOAD_RUN` / `NEUROASSIST_EMOTION_RUN`.
The record shapes and API are frozen in the [Data Model Contract v0.3](../docs/Data%20Model%20Contract.md).

**Caveats to state in a demo or report.**
- The combined state is simulated: workload and valence come from different people.
- The trained-model scenarios use subjects whose held-out fold model reads those segments
  well (Hinss sub-6 ses-1: easy read as not-high in 93% of windows, difficult as high in 87%;
  GAMEEMO S03/S17). Across all subjects, LOSO balanced accuracy is 0.670 (workload high vs
  not-high) and 0.695 (valence).
- All scenarios use the default 0.70 gate, chosen from offline coverage (at 0.70 the workload
  model keeps 51% of windows at 0.75 balanced accuracy, the valence model 57% at 0.83), not
  from these replays. The gate travels in `Session.policy` and the dashboard shows it.
- In the first ~15 s of some MATB blocks the workload model reads easy as high (a
  start-of-block transient, e.g. sub-9); the 30 s persistence rule absorbs short episodes.
- Valence labels are game-based (G1+G3 negative, G2+G4 positive), as in training,
  not per-participant SAM ratings.
- Windows come from the offline-filtered caches (zero-phase filters), so this is replay,
  not a causal real-time pipeline.

## Extras beyond the contract (additive)

- `Action.suggestion`: what to do during a break (rotates through `backend/suggestions.py`).
- `Scenario.confidence_gate`: per-scenario override of the policy gate.
- Summary: `processing_latency_ms` (p50/p95/max per interval, from window to decision),
  `expected_actions` (each declared expected action marked matched or not), `sources`
  (which model scored which recording).
