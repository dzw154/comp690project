# Data Model Contract

**Version 0.3 (as built)** · Dec 7, 2026 · @Nicholas
v0.3 is additive over v0.2: the binary high-workload model is used at runtime and the workload label `not_high` is added. Supersedes v0.1 (Nov 9, 2026). Every statement here describes what the code in this repo does today, unless it is marked **Deferred** or **Open**.

## Purpose and scope

This contract fixes the shapes of every record that flows from the Hinss and GAMEEMO datasets to the dashboard, so the ML pipeline (`src/`), the replay API (`backend/`) and the dashboard (`frontend/`) stay consistent. It is the single source of truth: where `docs/design.md`, `docs/dashboard-user-flow.md` or a code comment disagrees with it, this document wins, and the other place is the bug.

| Consumer | Implements | Code |
| --- | --- | --- |
| ML (training, evaluation, inference) | Datasets, windows, label maps, model inputs/outputs, saved model layout | `src/`, `scripts/`, `config.yaml` |
| Backend (FastAPI replay service) | Scenarios, runtime records, REST + SSE API, policy | `backend/` |
| Frontend (Next.js dashboard) | TypeScript mirror of the runtime records; Mock demo and EEG replay providers | `frontend/src/lib/contract/types.ts`, `frontend/src/lib/provider/` |

**Frozen in v0.2:** identifiers, enums, record fields, units, timestamps, null rules, event envelope, window cadence, label maps, model input shapes, endpoint list.
**Configuration, not contract:** numeric policy values (gate, persistence, cooldown, expiry). They travel as data in `Session.policy` and may change without a contract version bump.

### What changed in v0.3 (additive)

- `workload_label` gains **`not_high`**, produced by the binary high-workload model (`hinss/workload_high`). Consumers that do not know it render it as "Not high".
- The backend **prefers the binary model** for workload (it matches the joint-state rule, which only asks whether workload is high) and falls back to the 3-class model if no binary run exists (`NEUROASSIST_WORKLOAD_TASK`).
- Trained-model scenarios use the **default 0.70 gate** (the 0.55 override is removed), justified by offline coverage: at 0.70 the binary workload model keeps 51% of windows at 0.75 balanced accuracy and the calibrated valence model keeps 57% at 0.83.
- Trained-model scenarios replay Hinss **sub-6 ses-1** for workload.

### What changed from v0.1

| Topic | v0.1 said | v0.2 (implemented) |
| --- | --- | --- |
| Hinss source files | BIDS `.bdf` per subject-session | The authors' preprocessed EEGLAB epochs in `sourcedata/P??/S{1,2}/eeg/alldata_*_MATB{easy,med,diff}.set` |
| Hinss window | Open question whether a 1 s stride is possible | Confirmed contiguous 2 s epochs; **2 s window, 2 s hop** |
| GAMEEMO window | 2 s window, 1 s stride | **2 s window, 2 s hop** (one cadence for both datasets) |
| GAMEEMO sampling rate | Assumed 128 Hz | Confirmed 128 Hz; the *preprocessed* CSVs are used |
| Valence labels | Per-participant SAM ratings (transcription prerequisite) | **Game-based**: G1 boring + G3 horror = negative, G2 calm + G4 funny = positive. SAM transcription is deferred (see Open questions) |
| Hinss units | V | **µV** in caches and model inputs (converted on load) |
| Model artifact | `artifacts/<task>/<version>/manifest.json` | LOSO fold models under `model_weights/<run>/fold_SXX/` plus `results/<run>.json` (manifest: **Deferred**) |
| Storage / messaging | PostgreSQL, Redis, Celery | **MVP: one FastAPI process, sessions in memory.** PostgreSQL / Redis / Celery are **Deferred** |
| Mock sessions | Served by the backend | Mock demo runs **in the browser**; the backend only serves `eeg_replay` |

## Source datasets

| Property | Hinss2021 (workload) | GAMEEMO (emotion) |
| --- | --- | --- |
| Files read | `sourcedata/P01…P15/S1,S2/eeg/alldata_sbjXX_sessY_MATB{easy,med,diff}.set` | `(S01)…(S28)/Preprocessed EEG Data/.csv format/SxxG{1-4}AllChannels.csv` |
| Participants used | 15 × 2 sessions (session 3 is unlabeled; ignored) | 20 of 28. S14, S20–S23, S25, S26, S28 are excluded: > 50% of their windows fail the 150 µV peak-to-peak check |
| Conditions used | MATB-II `easy`, `med`, `diff` only. Resting state (`RS`) is not a class | 4 games, ~5 min each |
| Channels | 61 (EEGLAB `chanlocs` order), average reference | 14: AF3, AF4, F3, F4, F7, F8, FC5, FC6, O1, O2, P7, P8, T7, T8 |
| Sampling rate | 250 Hz (a 128 Hz copy is cached for the deep models) | 128 Hz |
| Preprocessing in this repo | None beyond V → µV (authors already filtered, re-referenced, ICA-cleaned) | Zero-phase FIR band-pass 1–45 Hz + 50 Hz notch over the whole recording (offline: uses future samples), then window rejection at > 150 µV peak-to-peak on any channel |
| Windows per recording | 149 contiguous 2 s epochs per condition block (verified against `events.tsv`: 2.000 s onsets, no gaps) | 149 non-overlapping 2 s windows per game before rejection |
| Cache | `cache/hinss/sub-XX_ses-Y_{250,128}hz.npz`: `X` (447, 61, 500 or 256) float32 µV, `condition`, `recording`, `order`, `start_s`, `ch_names`, `fp` | `cache/gameemo/sub-XX.npz`: `X` (n, 14, 256) float32 µV, `game`, `order`, `start_s`, `ch_names`, `fp`; `rejection_log.csv` |

Rules that every component relies on:

- **The datasets are never merged.** Separate caches, features, models and predictors. `src/data/common.concat` refuses to stack windows from different datasets, channel sets or sampling rates. Workload and emotion meet only in the joint-state rule.
- **No window crosses a block boundary.** Hinss: one window = one epoch inside one condition block. GAMEEMO: windows stay inside one game recording.
- **Caches carry a settings fingerprint (`fp`).** A cache built under different preprocessing settings is rebuilt automatically.
- Hinss event codes in the BIDS files differ from the README (`diff=1, easy=2, medium=3, rs=4`). The code keys on condition names, never on numeric values.

## Window cadence (frozen)

| | Workload (Hinss) | Emotion (GAMEEMO) |
| --- | --- | --- |
| Window length | 2.0 s | 2.0 s |
| Hop | 2.0 s | 2.0 s |
| Model input, classical models | 61 × 500 (250 Hz) | 14 × 256 (128 Hz) |
| Model input, deep models (EEGNet, ShallowNet) | 61 × 256 (128 Hz) | 14 × 256 (128 Hz) |
| Units | µV | µV |

`config.yaml: window` holds these values; `src/data/common.check_window` asserts them on every load, and `StatePredictor` rejects a window of any other shape. The replay scenario interval is also 2.0 s: one workload and one emotion prediction per interval.

## Label maps (frozen)

| Task (model) | Source | Model class | Contract label |
| --- | --- | --- | --- |
| `workload` (3-class) | Hinss `MATBeasy` | `easy` | `low` |
| | Hinss `MATBmed` | `medium` | `medium` |
| | Hinss `MATBdiff` | `difficult` | `high` |
| | Hinss `RS` | not a class | — |
| `valence` (2-class) | GAMEEMO G1 (boring), G3 (horror) | `negative` | `negative` |
| | GAMEEMO G2 (calm), G4 (funny) | `positive` | `positive` |
| `workload_high` (2-class, **runtime default since v0.3**) | `easy` + `med` / `diff` | `not_high` / `high` | `not_high` / `high` |
| `arousal` (2-class, evaluation only) | G1 + G2 / G3 + G4 | `low` / `high` | not used at runtime in v0.2 |
| `game` (4-class, benchmark only) | G1…G4 | `boring`, `calm`, `horror`, `funny` | not used at runtime |

Model class → contract label lives in `config.yaml: contract_labels`. The runtime emotion task is **valence**; "emotion" in runtime records always means valence.

## Field dictionary

Conventions apply to every record: JSON keys are `snake_case`; scenario-relative times are seconds as floats with an `_s` suffix; wall-clock times are ISO 8601 UTC strings with an `_at` suffix; runtime IDs are prefixed ULIDs (`ses_`, `prd_`, `jst_`, `dec_`, `act_`, `rsp_`); dataset IDs are deterministic strings built from source names. Nullable means the key is always present with `null`, never omitted. Additive optional fields may be absent in older payloads; consumers treat absent as `null`.

### Enumerations

| Enum | Values | Notes |
| --- | --- | --- |
| `dataset_id` | `hinss2021`, `gameemo` | |
| `task` | `workload`, `emotion` | One predictor per task per track |
| `workload_label` | `low`, `medium`, `high`, `not_high`, `unknown` | `low`/`medium`/`high` from the 3-class model; `not_high`/`high` from the binary model (v0.3). The joint-state rule only checks `high` |
| `valence_label` | `positive`, `negative`, `unknown` | No `neutral`; uncertainty is `unknown` |
| `joint_state` | `productive_focus`, `overload`, `ordinary_work`, `negative_unclear`, `unknown` | Display text: Possible productive focus, Possible overload or frustration, Ordinary working state, Negative affect with unclear cause, Unknown |
| `quality` | `valid`, `invalid`, `missing` | `invalid` = window rejected in preprocessing; `missing` = no recording scheduled or recording ended. Both force label `unknown` |
| `confidence_type` | `calibrated_probability`, `score` | `calibrated_probability` only for models calibrated on held-out training subjects (`bp_svm`, any `+cal` run); everything else is `score`. UI: "Model confidence" vs "Model score" |
| `data_mode` | `eeg_replay`, `mock` | Backend accepts only `eeg_replay` |
| `session_status` | `created`, `running`, `paused`, `completed`, `stopped`, `failed` | |
| `action_type` | `focus_mode`, `break_suggestion`, `slack_status` | `slack_status` is P1, never emitted in v0.2 |
| `action_status` | `pending`, `running`, `succeeded`, `failed`, `expired`, `cancelled`, `uncertain` | |
| `decision_outcome` | `no_action`, `waiting`, `action_requested`, `suppressed` | |
| `suppression_reason` | `replay_paused`, `automation_off`, `category_disabled`, `cooldown`, `already_active`, `low_confidence`, `stale_input`, `invalid_input`, `manual_override` | |
| `user_response` | `pause_for_break`, `dismiss`, `turn_off_focus`, `unhelpful` | `unhelpful` is P1 |
| `predictor` (scenario) | `model`, `stub` | `stub` = true label + seeded noise, never reported as accuracy |

### Runtime records (served by the API)

| Record | Field | Type | Null | Notes |
| --- | --- | --- | --- | --- |
| Session | `session_id`, `scenario_id`, `scenario_name` | string | no | |
| | `data_mode`, `status` | enum | no | |
| | `elapsed_s`, `duration_s`, `replay_speed` | number | no | Speed clamped to 0.25–8 |
| | `simulation` | boolean | no | Always `true` |
| | `preferences` | Preferences | no | `slack_enabled` forced `false` |
| | `policy` | Policy | no | The values the engine actually uses (see Policy) |
| | `model_versions`, `preprocessing_versions` | map task→string | no | Versions of the first track per task |
| | `created_at`, `ended_at` | datetime | `ended_at` yes | |
| Prediction | `event_id`, `session_id`, `seq`, `task`, `interval_index` | | no | `seq` per session, strictly increasing |
| | `scenario_start_s`, `scenario_end_s` | number | no | 2 s apart |
| | `source` | object | no | `dataset_id`, `source_participant_id` (`hinss2021:sub-9`, `gameemo:S03`), `recording_id` (`hinss2021:sub-9:ses-1`, `gameemo:S03:G4`), `window_id` (`hinss2021:sub-9:ses-1:diff:w00012`, `gameemo:S03:G4:w00005`), `source_start_s`, `source_end_s` (null only when no track is scheduled) |
| | `label` | enum | no | `unknown` when quality is not `valid` or confidence < gate |
| | `scores` | map class→number | yes | Smoothed (EMA) class scores; `null` when quality is not `valid` |
| | `confidence`, `confidence_type` | number 0–1, enum | yes | `null` when quality is not `valid` |
| | `quality`, `quality_reason` | enum, string | no, yes | Reason is plain language (e.g. "Model confidence 0.62 is below the 0.70 gate.") |
| | `model_version` | string | no | `<run_name>@fold_SXX`, `stub-0`, or `none` |
| | `preprocessing_version` | string | no | `<dataset>-prep-<run fingerprint>`, or `hinss-prep-0.1` / `gameemo-prep-0.1` for stubs |
| | `produced_at` | datetime | no | |
| Joint state | `state_event_id`, `session_id`, `seq`, `interval_index`, `scenario_time_s` | | no | |
| | `workload_event_id`, `emotion_event_id` | string | yes | `null` when that input is `missing` |
| | `candidate_state`, `confirmed_state` | joint_state | no | |
| | `candidate_since_s`, `qualifying_duration_s`, `required_duration_s` | number | yes | Drive the persistence countdown; `null` when steady |
| | `unknown_reason` | string | yes | Plain language |
| | `policy_version`, `simulation` | string, boolean | no | `simulation` always `true` |
| Decision | `decision_id`, `state_event_id`, `outcome`, `suppression_reason`, `reason_text`, `scenario_time_s` | | reason fields yes | One per interval whose explanation changes |
| Action | `action_id`, `decision_id`, `action_type`, `status` | | no | |
| | `reason_text`, `desired_state` | string, object | no | `{"focus_mode": true}` or `{"break_suggestion_visible": true}` |
| | `idempotency_key` | string | no | `{session_id}:{state_event_id}:{action_type}` |
| | `created_at`, `expires_at`, `cooldown_until` | datetime | expires yes | Wall clock (scaled by replay speed) |
| | `allowed_responses` | enum[] | no | `["pause_for_break","dismiss"]` for a shown break, `["turn_off_focus"]` for active focus |
| | `scenario_time_s` | number | no | For timeline markers |
| | `error_category` | string | yes | |
| | `suggestion` | string | yes | **Additive (v0.2).** Break activity, e.g. "Go for a 5-minute walk." (`backend/suggestions.py`, mirrored in `frontend/src/lib/mock/suggestions.ts`) |
| User response | `response_id`, `action_id`, `response`, `responded_at` | | no | |
| Preferences | `automatic_actions_enabled`, `focus_mode_enabled`, `break_suggestions_enabled`, `slack_enabled` | boolean | no | Defaults `true`, `true`, `true`, `false` |
| Policy | `policy_version`, `confidence_gate`, `entry_persistence_s`, `exit_persistence_s`, `cooldown_s`, `break_expiry_s`, `focus_lifetime_s`, `stale_limit_intervals` | | no | Defaults below |

### Policy (configuration, `backend/settings.py`; mirrored by the mock in `frontend/src/lib/mock/fixtures.ts`)

| Key | Default | Meaning |
| --- | --- | --- |
| `policy_version` | `policy-0.1` | |
| `confidence_gate` | 0.70 (a scenario may override; the shipped scenarios do not) | Prediction label is `unknown` below it |
| `entry_persistence_s` | 30 | Qualifying scenario time to confirm `productive_focus` or `overload` |
| `exit_persistence_s` | 10 | To confirm any other state |
| `cooldown_s` | 300 | Per action category |
| `break_expiry_s` / `focus_lifetime_s` | 120 / 180 | Action lifetimes |
| `stale_limit_intervals` | 2 | A missing/invalid input reuses the last valid label for up to 2 intervals, then becomes `unknown` |
| EMA `alpha` (backend setting) | 0.3 | Score smoothing per track; reset at every new recording and after a rejected window |

### Joint-state rule (frozen)

| Workload | Valence | `joint_state` | Default action |
| --- | --- | --- | --- |
| high | positive | `productive_focus` | `focus_mode` after 30 s |
| high | negative | `overload` | `break_suggestion` after 30 s |
| low / medium / not_high | positive | `ordinary_work` | none |
| low / medium / not_high | negative | `negative_unclear` | none (never a break on valence alone) |
| any `unknown` (after the stale bridge) | any | `unknown` | none; suppress new actions |

## Model contract (ML → backend)

### Saved models (what the backend loads)

| Item | Location | Content |
| --- | --- | --- |
| Run results | `results/<run_name>.json` | Config, fingerprint, per-fold metrics, summary, `complete` flag |
| Fold model | `model_weights/<run_name>/fold_SXX/<Model>_final.{joblib,pt}` | Fitted pipeline/network + `run` config, `ch_names`, `sfreq`, `class_names`, `input_kind`, `fold`, fingerprint |
| Settings fingerprint | `model_weights/<run_name>/fingerprint.json` | Guards against mixing outputs from different settings |

`<run_name>` = `<dataset>[-<task>]_<model>[+rc|+ea][+cal]_<scheme>_<scaling>[_tag]`, e.g. `hinss_bp_lr_loso_train-only`, `gameemo-valence_eegnet+cal_loso_train-only`.

**Selection rule (backend):** per runtime task, among complete LOSO, `train-only`, non-aligned, non-dummy runs with saved fold models: first the preferred model task (workload: `hinss/workload_high`, then `hinss/workload`; emotion: `gameemo/valence`), then the highest mean balanced accuracy. Overridable with `NEUROASSIST_WORKLOAD_TASK`, `NEUROASSIST_WORKLOAD_RUN`, `NEUROASSIST_EMOTION_RUN`. Currently: `hinss-workload_high_bp_lr_loso_train-only` (0.670) and `gameemo-valence_eegnet+cal_loso_train-only_mps` (0.695).

**Held-out rule (frozen):** a replay track of subject X is scored **only** by `fold_SXX` of the chosen run (the model trained without X). If that fold model is missing, the track falls back to the stub and its `model_version` says `stub-0`.

**Not loadable at runtime:** runs with `--align` or `subject-calibrated` scaling (they need a calibration recording; `StatePredictor` refuses them).

### Inference interface

`src.inference.StatePredictor(path).update(window, ch_names)` → `{proba, smoothed, state, class_name, contract_label, confidence, p_high, latency_ms}`.
It reorders channels by name, rejects any window whose shape is not (channels, 2 s × sfreq), computes band power or covariance when the model needs it, and applies EMA smoothing. The backend uses `smoothed` as the prediction `scores`.

### Model output rules

- `scores` has one key per contract class of the model that produced it (`low/medium/high`, `not_high/high`, or `negative/positive`); values sum to 1 ± 0.001.
- `label` = arg-max class when `quality = valid` and `confidence ≥ gate`; otherwise `unknown` with a `quality_reason`.
- Stub predictors (`predictor: "stub"`) read the true segment label and add seeded noise. They exist to exercise the policy and must never be reported as model accuracy.

### Planned artifact manifest (**Deferred**)

A frozen export (`artifacts/<task>/<model_version>/manifest.json` with classes, expected channels, sampling rate, window, preprocessing version, confidence type and gate, eval report) replaces "best run in `results/`" before any deployment outside this repo. Until then the fold files above are the artifact.

## Scenario manifest (`backend/scenarios/<scenario_id>.json`)

```json
{
  "scenario_id": "replay-focus-then-overload",
  "name": "Focus, then overload (trained models)",
  "description": "…",
  "duration_s": 220,
  "interval_s": 2.0,
  "predictor": "model",
  "tracks": [
    {"task": "workload", "subject": 6, "session": 1, "segment": "easy", "scenario_start_s": 0, "source_offset_s": 60},
    {"task": "workload", "subject": 6, "session": 1, "segment": "diff", "scenario_start_s": 50, "source_offset_s": 0},
    {"task": "emotion", "subject": 3, "segment": "G4", "scenario_start_s": 0, "source_offset_s": 10},
    {"task": "emotion", "subject": 17, "segment": "G3", "scenario_start_s": 100, "source_offset_s": 10}
  ],
  "expected_actions": [
    {"action_type": "focus_mode", "earliest_s": 70, "latest_s": 110},
    {"action_type": "break_suggestion", "earliest_s": 150, "latest_s": 190}
  ]
}
```

- `segment`: Hinss `easy` | `medium` | `diff` (+ `session` 1 or 2); GAMEEMO `G1`–`G4`. A track plays from `scenario_start_s` until the next track of the same task starts.
- `predictor`: `model` (trained fold models, held-out rule) or `stub`.
- `confidence_gate` (optional, additive): overrides the policy gate for this scenario.
- `expected_actions`: declared before scoring; the summary reports which were matched (policy metrics).
- Shipped scenarios: `replay-focus-then-overload`, `replay-negative-light-work` (trained models), `stub-focus-then-overload` (stub); all use the default 0.70 gate.

## API contract (prefix `/api/v1`, implemented in `backend/main.py`)

| Method | Path | Body or query | Returns |
| --- | --- | --- | --- |
| GET | `/health` | | `{api, workers, db, redis, active_sessions, models}`; `db` and `redis` are `"not_used"` in the MVP; `models` names the run chosen per task |
| GET | `/scenarios` | | `Scenario[]`: `scenario_id, name, description, data_mode, duration_s, interval_s, sources[{task, dataset_id, description}], available_actions, simulation` |
| POST | `/sessions` | `{scenario_id, data_mode: "eeg_replay", preferences, replay_speed?}` + optional `Idempotency-Key` | `201 Session`; a repeated key returns the same session |
| GET | `/sessions/{id}` | | `SessionSnapshot`: `session, latest_predictions{task}, latest_joint_state, latest_decision, active_actions[], manual_overrides[], last_seq` |
| POST | `/sessions/{id}/commands` | `{command: "pause" \| "resume" \| "end", command_id?}` | `202 {command_id, status: "pending"}`; result arrives as `session.updated` |
| PATCH | `/sessions/{id}/preferences` | Partial `Preferences` | `200 Preferences` |
| POST | `/actions/{id}/responses` | `{response, response_id?}` | `201 UserResponse` |
| GET | `/sessions/{id}/events` | `?after_seq=&limit=` (max 500) | `{items: Event[], next_after_seq}` |
| GET | `/sessions/{id}/summary` | | `SessionSummary` (below) |
| GET | `/sessions/{id}/stream` | `Last-Event-ID` = last `seq` | `text/event-stream`; `id:` = `seq`, `event:` = type; keep-alive comment every 10 s |

`SessionSummary`: `session_id, scenario_id, scenario_name, data_mode, status, processed_duration_s, duration_s, state_durations_s{joint_state}, startup_interval_s, unknown_duration_s, actions_by_type{type: {total, succeeded, failed, uncertain, cancelled, expired}}, suggestion_responses{response: n}, suppressed_decisions{reason: n}, timeline[{t, workload, valence, workload_conf, valence_conf, state}], actions[], model_versions, policy_version`, plus additive `processing_latency_ms{p50, p95, max, intervals}`, `expected_actions[{action_type, earliest_s, latest_s, matched, at_s}]`, `sources[]`.

### Event envelope (SSE and `/events`)

```json
{"seq": 412, "type": "prediction.created", "session_id": "ses_01JC…", "scenario_time_s": 52.0,
 "emitted_at": "2026-12-07T15:04:05.120Z", "data": { }}
```

`type` ∈ `session.updated`, `prediction.created`, `joint_state.updated`, `decision.created`, `action.updated`, `user_response.created`, `preferences.updated`. The frontend deduplicates by `seq` and, after a gap, calls `/events?after_seq=` before resuming.

### Errors

Every non-2xx body is `{"error": {"code", "message", "details"}}`. Codes: `session_not_found` (404), `scenario_not_found` (404), `invalid_command_for_status` (409), `action_not_respondable` (409), `validation_error` (422, including a `mock` session request), `dependency_unavailable` (503, e.g. a missing cache file).

## Example payloads

### `prediction.created` (valid workload, trained model)

```json
{
  "event_id": "prd_01JC8W", "session_id": "ses_01JC8A", "seq": 61, "task": "workload",
  "interval_index": 26, "scenario_start_s": 52.0, "scenario_end_s": 54.0,
  "source": {"dataset_id": "hinss2021", "source_participant_id": "hinss2021:sub-6",
             "recording_id": "hinss2021:sub-6:ses-1", "window_id": "hinss2021:sub-6:ses-1:diff:w00011",
             "source_start_s": 22.0, "source_end_s": 24.0},
  "label": "high", "scores": {"not_high": 0.17, "high": 0.83},
  "confidence": 0.83, "confidence_type": "score",
  "quality": "valid", "quality_reason": null,
  "model_version": "hinss-workload_high_bp_lr_loso_train-only@fold_S06",
  "preprocessing_version": "hinss-prep-<fingerprint>",
  "produced_at": "2026-12-07T15:04:05.120Z"
}
```

### `prediction.created` (rejected GAMEEMO window)

```json
{
  "event_id": "prd_01JC9B", "seq": 104, "task": "emotion", "interval_index": 52,
  "label": "unknown", "scores": null, "confidence": null, "confidence_type": null,
  "quality": "invalid", "quality_reason": "Window rejected in preprocessing: peak-to-peak amplitude above 150 µV."
}
```

### `action.updated` (break suggestion shown)

```json
{
  "action_id": "act_01JCA2", "decision_id": "dec_01JCA1", "action_type": "break_suggestion",
  "status": "succeeded", "reason_text": "The replay has shown sustained high workload with negative valence.",
  "desired_state": {"break_suggestion_visible": true},
  "idempotency_key": "ses_01JC8A:jst_01JCA0:break_suggestion",
  "created_at": "2026-12-07T15:04:41.300Z", "expires_at": "2026-12-07T15:06:41.300Z",
  "cooldown_until": "2026-12-07T15:09:41.300Z",
  "allowed_responses": ["pause_for_break", "dismiss"], "scenario_time_s": 164.0,
  "error_category": null, "suggestion": "Go for a 5-minute walk."
}
```

Joint-state, decision and session payloads follow the field dictionary above; `tests/test_backend.py` exercises every event type.

## Validation, versioning and change process

- **Where the contract lives in code:** `backend/engine.py` (record construction), `frontend/src/lib/contract/types.ts` (TypeScript mirror), `config.yaml` (window, label maps, contract labels). A change here must land in all three in the same PR.
- **Additive changes** (new optional field, new enum value the UI can render) bump the minor version (v0.3 → v0.4).
- **Breaking changes** (rename, type change, removed field, new required field, a different window cadence or label map) bump the major version and need sign-off from the ML, backend and frontend owners.
- **Tests:** `tests/test_pipeline.py` (dataset guard, 2 s window contract, inference shapes), `tests/test_backend.py` (policy branches, HTTP API), `tests/test_checkpoint_resume.py`.
- **Runtime guards:** `StatePredictor` rejects wrong window shapes and missing channels; the backend rejects a model whose classes do not map onto the contract labels; replay of subject X uses only fold X.
- **Version stamps:** every prediction carries `model_version` and `preprocessing_version`; every joint state carries `policy_version`; the session records all of them.

## Open questions and decisions still needed

- [ ] **SAM labels.** Valence is game-based in v0.2. Transcribing the 112 SAM forms (`gameemo_sam_ratings.csv`) would allow participant-rated labels; decide whether that is in scope before the final report.
- [x] **High-workload runtime model.** Resolved in v0.3: new label `not_high`; the binary model is the runtime default.
- [x] **Score gate.** Resolved in v0.3: default 0.70 for every scenario, justified by offline coverage (see "What changed in v0.3").
- [ ] **Causal preprocessing.** GAMEEMO caches use zero-phase (non-causal) filters; replay is therefore not a real-time pipeline. Accept and disclose, or add a causal filter path for replay.
- [ ] **Persistence and Redis/PostgreSQL.** Sessions are in memory and lost on restart. Decide whether the final demo needs the deferred storage layer.
- [ ] Should ground-truth labels appear in the dashboard's session-details panel for replay, or stay offline only?

Assumptions: one local user, no authentication, all joint states `simulation=true`, demographics never leave the backend.
