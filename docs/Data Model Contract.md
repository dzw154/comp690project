# Data Model Contract

Nov 9, 2026 · @Nicholas

## Purpose and scope

This contract freezes the shapes of every record that flows from the Hinss and GAMEEMO datasets to the dashboard, so backend and frontend can build against fixtures now and swap in trained models later without schema changes. It refines the Data Contracts table in `docs/design.md` and the UI-facing table in `docs/dashboard-user-flow.md`; where they disagree, this document wins once approved.

| Consumer | Uses this contract for | Can start now? |
| --- | --- | --- |
| Backend (FastAPI, Pydantic, PostgreSQL) | Pydantic models, SQLAlchemy tables, Alembic migration 001, REST and SSE payloads | Yes, with a stub classifier that emits fixture predictions |
| Frontend (Next.js, TypeScript) | TypeScript types, mock data provider, fixture scenarios | Yes, through the Mock demo mode |
| ML (training and eval) | Model artifact manifest, label maps, the `Prediction` output shape | Yes; must export artifacts in the shape defined here |

**Frozen now (v0.1):** identifiers, enums, record fields, units, timestamps, null rules, event envelope.

**Provisional until model eval:** numeric thresholds (confidence gate 0.70, 30 s entry, 10 s exit, 5 min cooldown), whether `confidence_type` is `calibrated_probability` or `score`, final GAMEEMO valence cut-off, and the `model_version` strings. These travel as data in configuration records, never as constants in code.

## Source datasets

Both datasets are on disk in the project folder and were inspected file by file; the numbers below come from those files, not from the papers.

| Property | Hinss2021 (workload) | GAMEEMO (emotion) |
| --- | --- | --- |
| Folder | `hinss dataset/` (BIDS 1.9.0, NEMAR deposit v1.1.0, 2026-10-14) | `Database for Emotion Recognition System ... GAMEEMO/GAMEEMO/` |
| Participants | 15 (`sub-1` … `sub-15`) | 28 (`(S01)` … `(S28)`) |
| Sessions per participant | 2 (`ses-1`, `ses-2`) | 1 session, 4 games (`G1` … `G4`) |
| Recordings | 30 BDF files, one per subject-session | 112 recordings (28 × 4), each as raw and preprocessed, CSV and MAT |
| Channels | 61 EEG, 10-20 montage, reference Fpz, all `status=good` | 14 EEG: AF3, AF4, F3, F4, F7, F8, FC5, FC6, O1, O2, P7, P8, T7, T8 |
| Sampling rate | 250 Hz | 128 Hz (not stated in files; from the GAMEEMO record — confirm) |
| Length per recording | 953.996 s (238,500 samples) | 38,252 samples ≈ 298.8 s |
| Units | V (per `channels.tsv`) | µV-scale floats, unlabelled in CSV |
| Labels | Per 2 s event: `rs` 30, `easy` 149, `medium` 149, `diff` 149 per session | Per game: SAM valence and arousal (9-point: 5 manikins plus the 4 dots between) plus five 1–10 ratings (satisfied, boring, horrible, calm, funny) |
| Label storage | `*_events.tsv` (machine readable) | `SAM Ratings/G1.pdf` … `G4.pdf`, 112 scanned forms with circled answers (not machine readable) |
| Demographics | `participants.tsv`: age 23.9 for everyone, sex and hand `n/a` | On each SAM form: gender, age, played before, memory association |
| License | CC-BY-SA-4.0 | Mendeley Data record (check terms before redistribution) |

Findings that change the contract:

- **Hinss event codes differ from the README.** Files use `diff=1, easy=2, medium=3, rs=4`; the README lists `rs=1, easy=2, medium=3, diff=4`. The contract keys on `trial_type` strings, never on numeric `value`.
- **Each Hinss BDF is a concatenation of four condition blocks** in the order rs (0–60 s), easy (60–358 s), medium (358–656 s), diff (656–954 s). Block boundaries are discontinuities; no window may cross them.
- **Hinss events are 2 s released epochs** (1.996 s, 500 samples, back to back). The window unit for workload is one epoch; the design's 1 s stride is only valid if epochs prove contiguous inside a block (open question).
- **GAMEEMO labels need a transcription step.** SAM ratings exist only as PDFs, so a hand-entered `gameemo_sam_ratings.csv` (schema in the field dictionary) is a prerequisite for training and for any replay that shows ground truth.
- **Game name is not the label.** G1 Train Sim World, G2 Unravel, G3 Slender, G4 Goat Simulator are stimulus IDs only; valence comes from each participant's SAM rating, as `design.md` requires.
- `sourcedata/` (Hinss originals, including a session 3 per participant) and `Gameplays/*.mp4` are out of scope for runtime.

## Canonical data model

Twelve records in two layers: offline records describe the datasets and models on disk; runtime records are written per replay session and are the only ones the API serves.

&#91;embedded content: canonical data model · offline and runtime records\]

A prediction joins the two layers: it names the dataset window it scored and the model artifact that scored it. Each scenario interval pairs one workload and one emotion prediction into a joint state; a decision on that state creates at most one action, whose attempts and user responses are logged under it.

## Field dictionary

Conventions apply to every record: JSON keys are `snake_case`; scenario-relative times are seconds as floats with an `_s` suffix; wall-clock times are ISO 8601 UTC strings with an `_at` suffix; runtime IDs are prefixed ULIDs (`ses_`, `prd_`, `jst_`, `dec_`, `act_`, `rsp_`); dataset IDs are deterministic strings built from source names. Nullable means the key is always present with `null`, never omitted.

### Enumerations

| Enum | Values | Notes |
| --- | --- | --- |
| `dataset_id` | `hinss2021`, `gameemo` |  |
| `task` | `workload`, `emotion` | One model per task |
| `workload_label` | `low`, `medium`, `high`, `unknown` | From Hinss `easy`, `medium`, `diff`; `rs` is never a class |
| `valence_label` | `positive`, `negative`, `unknown` | No `neutral`; uncertainty is `unknown` |
| `joint_state` | `productive_focus`, `overload`, `ordinary_work`, `negative_unclear`, `unknown` | Display text: Possible productive focus, Possible overload or frustration, Ordinary working state, Negative affect with unclear cause, Unknown |
| `quality` | `valid`, `invalid`, `missing` | `invalid` and `missing` force label `unknown` |
| `confidence_type` | `calibrated_probability`, `score` | UI shows "Model confidence" or "Model score" |
| `data_mode` | `eeg_replay`, `mock` |  |
| `session_status` | `created`, `running`, `paused`, `completed`, `stopped`, `failed` |  |
| `action_type` | `focus_mode`, `break_suggestion`, `slack_status` | `slack_status` is P1 |
| `action_status` | `pending`, `running`, `succeeded`, `failed`, `expired`, `cancelled`, `uncertain` |  |
| `decision_outcome` | `no_action`, `waiting`, `action_requested`, `suppressed` |  |
| `suppression_reason` | `replay_paused`, `automation_off`, `category_disabled`, `cooldown`, `already_active`, `low_confidence`, `stale_input`, `invalid_input`, `manual_override` |  |
| `user_response` | `pause_for_break`, `dismiss`, `turn_off_focus`, `unhelpful` | `unhelpful` is P1 |

### Dataset layer (offline, read-only at runtime)

| Record | Field | Type | Null | Notes |
| --- | --- | --- | --- | --- |
| Recording | `recording_id` | string | no | `hinss2021:sub-1:ses-1`, `gameemo:S01:G1` |
|  | `dataset_id` | enum | no |  |
|  | `source_participant_id` | string | no | `hinss2021:sub-1`, `gameemo:S01`; never shown as a real person |
|  | `session_or_stimulus` | string | no | `ses-1`, `ses-2`, or `G1` … `G4` |
|  | `file_path` | string | no | Relative to the dataset root |
|  | `sampling_rate_hz` | number | no | 250 or 128 |
|  | `n_samples` | integer | no | 238500 (Hinss), 38252 (GAMEEMO) |
|  | `channels` | string\[\] | no | Native order from the file |
| Segment | `segment_id` | string | no | `{recording_id}:{label}` e.g. `hinss2021:sub-1:ses-1:easy` |
|  | `start_s`, `end_s` | number | no | Contiguous block; windows never cross its edges |
|  | `source_label` | string | no | `rs`, `easy`, `medium`, `diff`, or `G1` … `G4` |
|  | `target_label` | enum | yes | `workload_label` or `valence_label` after the label map; `null` for `rs` or excluded ratings |
| Window | `window_id` | string | no | `{recording_id}:w{index:05d}` |
|  | `segment_id` | string | no |  |
|  | `start_s`, `end_s`, `start_sample` | number, number, integer | no | Source-recording time |
| SAM rating | `source_participant_id`, `stimulus` | string | no | Primary key; transcribed from the PDFs |
|  | `valence`, `arousal` | integer 1–9 | yes | `null` if unreadable |
|  | `satisfied`, `boring`, `horrible`, `calm`, `funny` | integer 1–10 | yes |  |
|  | `played_before`, `memory_association` | boolean | yes |  |
|  | `gender`, `age` | string, integer | yes | Never sent to the frontend |
|  | `transcribed_by`, `transcribed_at` | string, datetime | no | Audit trail for the manual step |

### Runtime layer (PostgreSQL, API)

| Record | Field | Type | Null | Notes |
| --- | --- | --- | --- | --- |
| Prediction | `event_id`, `session_id`, `seq` | string, string, integer | no | `seq` is per session, strictly increasing |
|  | `task` | enum | no |  |
|  | `interval_index` | integer | no | Scenario interval this window fills |
|  | `scenario_start_s`, `scenario_end_s` | number | no |  |
|  | `source` | object | no | `dataset_id`, `source_participant_id`, `recording_id`, `window_id`, `source_start_s`, `source_end_s`; all `null`-free in replay, a fixed `mock:*` ID in mock mode |
|  | `label` | enum | no | `workload_label` or `valence_label` |
|  | `scores` | map class→number | yes | `null` when quality is not `valid` |
|  | `confidence`, `confidence_type` | number 0–1, enum | yes | `null` when quality is not `valid` |
|  | `quality`, `quality_reason` | enum, string | no, yes |  |
|  | `model_version`, `preprocessing_version` | string | no | `mock-0` in mock mode |
|  | `produced_at` | datetime | no |  |
| Joint state | `state_event_id`, `session_id`, `seq`, `interval_index` |  | no |  |
|  | `workload_event_id`, `emotion_event_id` | string | yes | `null` when that input is missing |
|  | `scenario_time_s` | number | no |  |
|  | `candidate_state`, `confirmed_state` | enum | no | `joint_state` |
|  | `candidate_since_s`, `qualifying_duration_s`, `required_duration_s` | number | yes | Drives the persistence countdown |
|  | `unknown_reason` | string | yes | Plain language, shown in the UI |
|  | `policy_version` | string | no |  |
|  | `simulation` | boolean | no | Always `true` in v0.1 |
| Decision | `decision_id`, `state_event_id`, `outcome`, `suppression_reason`, `reason_text` |  | reason nullable | One per interval that changes the explanation |
| Action | `action_id`, `decision_id`, `action_type`, `status` |  | no |  |
|  | `reason_text`, `desired_state` | string, object | no | e.g. `{"focus_mode": true}` |
|  | `idempotency_key` | string | no | `{session_id}:{state_event_id}:{action_type}`, unique |
|  | `created_at`, `expires_at`, `cooldown_until` | datetime | expires and cooldown nullable | Wall clock, not scenario time |
|  | `allowed_responses` | enum\[\] | no | e.g. `["pause_for_break", "dismiss"]` |
| Action outcome | `action_id`, `attempt`, `started_at`, `finished_at`, `result`, `error_category`, `external_ref` |  | finished, error, ref nullable |  |
| User response | `response_id`, `action_id`, `response`, `responded_at` |  | no |  |
| Preferences | `automatic_actions_enabled`, `focus_mode_enabled`, `break_suggestions_enabled`, `slack_enabled` | boolean | no | Defaults `true`, `true`, `true`, `false` |

## Model inference contract

The backend calls each model through one interface, `predict(window) -> Prediction`, and a stub that returns fixture predictions implements it today. ML delivers real models as artifact folders whose `manifest.json` matches the shape below; the backend rejects an artifact whose channels, sampling rate or window length differ from the input instead of resampling silently.

### Label maps (v0.1)

| Task | Source value | Model class | Status |
| --- | --- | --- | --- |
| Workload | Hinss `easy` | `low` | Frozen |
| Workload | Hinss `medium` | `medium` | Frozen |
| Workload | Hinss `diff` | `high` | Frozen |
| Workload | Hinss `rs` | not a class (kept as rest baseline) | Frozen |
| Emotion | SAM valence 1–4 | `negative` | Provisional |
| Emotion | SAM valence 5 | excluded from training | Provisional |
| Emotion | SAM valence 6–9 | `positive` | Provisional |

### Model input

| Field | Workload model | Emotion model |
| --- | --- | --- |
| Array shape | 61 channels × 500 samples | 14 channels × 256 samples (2 s at 128 Hz) |
| Channel order | As listed in the artifact's `expected_channels` | As listed in `expected_channels` |
| Units | V | µV |
| Window | One 2 s Hinss epoch | 2 s window, 1 s stride, inside one game recording |

### Artifact manifest (`artifacts/<task>/<model_version>/manifest.json`)

```json
{
  "model_id": "workload-logreg-bandpower",
  "_comment": "example values only",
  "model_version": "workload-2026.11.0",
  "task": "workload",
  "dataset_id": "hinss2021",
  "classes": ["low", "medium", "high"],
  "expected_channels": ["Fp1", "Fz", "F3", "..."],
  "sampling_rate_hz": 250,
  "window_s": 2.0,
  "stride_s": 2.0,
  "preprocessing_version": "hinss-prep-0.1",
  "feature_set": "log_bandpower_theta_alpha_beta",
  "confidence_type": "calibrated_probability",
  "confidence_gate": 0.70,
  "trained_at": "2026-11-20T00:00:00Z",
  "eval_report": "reports/workload-2026.11.0.json"
}
```

### Model output rules

- `scores` has one key per entry in `classes`; for `calibrated_probability` the values sum to 1 ± 0.001.
- `label` is the arg-max class when `quality=valid` and `confidence >= confidence_gate`; otherwise the model still returns its arg-max in `scores`, and the backend sets `label` to `unknown`.
- Until real models exist the stub sets `model_version` to `stub-0`, reads the true segment label, and adds seeded noise, so replay exercises every branch without claiming accuracy.

## API contract guidance

REST returns authoritative snapshots and accepts commands; one SSE stream per session pushes the same records as they are persisted. All bodies are the records in the field dictionary, so backend Pydantic models and frontend TypeScript types are generated from one OpenAPI schema (`/openapi.json`).

### Endpoints (v1, prefix `/api/v1`)

| Method | Path | Body or query | Returns |
| --- | --- | --- | --- |
| GET | `/scenarios` |  | `Scenario[]` (ID, name, description, `data_mode`, `duration_s`, source summary) |
| POST | `/sessions` | `{scenario_id, data_mode, preferences}` + `Idempotency-Key` header | `201 Session`; a repeated key returns the same session |
| GET | `/sessions/{id}` |  | `SessionSnapshot` (session, latest prediction per task, latest joint state, active actions, preferences, `last_seq`) |
| POST | `/sessions/{id}/commands` | `{command: "pause" \| "resume" \| "end", command_id}` | `202 {command_id, status: "pending"}`; the result arrives as a `session.updated` event |
| PATCH | `/sessions/{id}/preferences` | Partial `Preferences` | `200 Preferences` (confirmed values) |
| POST | `/actions/{id}/responses` | `{response, response_id}` | `201 UserResponse` |
| GET | `/sessions/{id}/events` | `?after_seq=&limit=` (max 500) | `{items: Event[], next_after_seq}` for catch-up after reconnect |
| GET | `/sessions/{id}/summary` |  | `SessionSummary` |
| GET | `/sessions/{id}/stream` | `Last-Event-ID` header = last `seq` | `text/event-stream` |
| GET | `/health` |  | `{api, workers, db, redis}` each `ok` \| `degraded` |

### Event envelope (SSE and `/events`)

```json
{
  "seq": 412,
  "type": "prediction.created",
  "session_id": "ses_01JC...",
  "scenario_time_s": 52.0,
  "emitted_at": "2026-11-09T15:04:05.120Z",
  "data": { }
}
```

`type` is one of `session.updated`, `prediction.created`, `joint_state.updated`, `decision.created`, `action.updated`, `user_response.created`, `preferences.updated`. SSE `id:` equals `seq`; the frontend deduplicates by `seq` and, after a gap, calls `/events?after_seq=` before resuming the stream.

### Errors

Every non-2xx body is `{"error": {"code", "message", "details"}}`. Codes: `session_not_found` (404), `scenario_not_found` (404), `invalid_command_for_status` (409, e.g. resume while running), `action_not_respondable` (409, expired or already answered), `validation_error` (422), `dependency_unavailable` (503).

## Example payloads and mock data

These payloads are the seed fixtures: frontend loads them in the mock provider, backend uses them as contract tests. IDs are shortened; source fields point at real files.

### Scenario manifest (`scenarios/focus-then-overload.json`)

```json
{
  "scenario_id": "focus-then-overload",
  "name": "Focus, then overload",
  "data_mode": "eeg_replay",
  "duration_s": 180,
  "interval_s": 2.0,
  "replay_speed": 1.0,
  "seed": 42,
  "tracks": [
    {"task": "workload", "scenario_start_s": 0, "recording_id": "hinss2021:sub-3:ses-1", "segment": "medium", "source_offset_s": 0},
    {"task": "workload", "scenario_start_s": 20, "recording_id": "hinss2021:sub-3:ses-1", "segment": "diff", "source_offset_s": 0},
    {"task": "emotion", "scenario_start_s": 0, "recording_id": "gameemo:S07:G4", "source_offset_s": 10},
    {"task": "emotion", "scenario_start_s": 60, "recording_id": "gameemo:S07:G3", "source_offset_s": 10}
  ],
  "expected_actions": [
    {"action_type": "focus_mode", "earliest_s": 50, "latest_s": 56},
    {"action_type": "break_suggestion", "earliest_s": 90, "latest_s": 96}
  ],
  "simulation": true
}
```

The recording choices are placeholders until the SAM ratings for S07 are transcribed; the valence of a track must come from its rating, not from the game.

### `prediction.created` (valid workload)

```json
{
  "event_id": "prd_01JC8W", "session_id": "ses_01JC8A", "seq": 61, "task": "workload",
  "interval_index": 26, "scenario_start_s": 52.0, "scenario_end_s": 54.0,
  "source": {"dataset_id": "hinss2021", "source_participant_id": "hinss2021:sub-3",
             "recording_id": "hinss2021:sub-3:ses-1", "window_id": "hinss2021:sub-3:ses-1:w00344",
             "source_start_s": 688.004, "source_end_s": 690.0},
  "label": "high", "scores": {"low": 0.08, "medium": 0.14, "high": 0.78},
  "confidence": 0.78, "confidence_type": "calibrated_probability",
  "quality": "valid", "quality_reason": null,
  "model_version": "stub-0", "preprocessing_version": "hinss-prep-0.1",
  "produced_at": "2026-11-09T15:04:05.120Z"
}
```

### `prediction.created` (invalid emotion window)

```json
{
  "event_id": "prd_01JC9B", "seq": 104, "task": "emotion", "interval_index": 52,
  "label": "unknown", "scores": null, "confidence": null, "confidence_type": null,
  "quality": "invalid", "quality_reason": "amplitude above 150 µV on 3 of 14 channels"
}
```

### `joint_state.updated` (waiting on persistence)

```json
{
  "state_event_id": "jst_01JC8X", "seq": 63, "interval_index": 26, "scenario_time_s": 54.0,
  "workload_event_id": "prd_01JC8W", "emotion_event_id": "prd_01JC8V",
  "candidate_state": "productive_focus", "confirmed_state": "ordinary_work",
  "candidate_since_s": 30.0, "qualifying_duration_s": 24.0, "required_duration_s": 30.0,
  "unknown_reason": null, "policy_version": "policy-0.1", "simulation": true
}
```

### `action.updated` (break suggestion shown)

```json
{
  "action_id": "act_01JCA2", "decision_id": "dec_01JCA1", "action_type": "break_suggestion",
  "status": "succeeded", "reason_text": "The replay has shown sustained high workload with negative valence.",
  "desired_state": {"break_suggestion_visible": true},
  "idempotency_key": "ses_01JC8A:jst_01JCA0:break_suggestion",
  "created_at": "2026-11-09T15:04:41.300Z", "expires_at": "2026-11-09T15:06:41.300Z",
  "cooldown_until": "2026-11-09T15:09:41.300Z",
  "allowed_responses": ["pause_for_break", "dismiss"]
}
```

### Mock fixture set

| Fixture | Covers | Source in `dashboard-user-flow.md` |
| --- | --- | --- |
| `mock-walkthrough-3min` | Ordinary work, focus mode at \~50 s, break at \~90 s, unknown 100–120 s, recovery | Demonstration walkthrough |
| `mock-low-confidence` | Every prediction below the gate; joint state `unknown`, decisions `suppressed` | Low confidence |
| `mock-connection-loss` | Stream drops at 40 s, catch-up through `/events` | Connection lost, Reconnecting |
| `mock-action-failure` | Focus mode `failed`, then a break `uncertain` | Action failed, outcome uncertain |

## Validation, versioning and change process

The contract is version `0.1` and lives in the repo as `contracts/schema/*.json` (JSON Schema generated from the Pydantic models); this doc is the human-readable source until that file exists.

- **Additive changes** (new optional field, new enum value the UI can render as unknown) bump the minor version and need no frontend release first.
- **Breaking changes** (rename, type change, removed field, new required field) bump the major version, add a new `/api/v2` route, and need sign-off from one backend and one frontend owner.
- **Contract tests**: the backend validates every fixture in section 7 against its Pydantic models in CI; the frontend type-checks the same fixtures against generated TypeScript types.
- **Runtime guards**: the API rejects a model artifact whose `classes`, `expected_channels`, `sampling_rate_hz` or `window_s` do not match the scenario's recordings, and fails session creation with `dependency_unavailable`.
- **Version stamps**: every prediction carries `model_version` and `preprocessing_version`; every joint state carries `policy_version`; the session stores all three so a summary can be traced to exact artifacts.

## Open questions and assumptions

- [ ] Who transcribes the 112 GAMEEMO SAM forms into `gameemo_sam_ratings.csv`, and do we double-enter a sample to check errors?
- [ ] Valence cut-off: keep 1–4 negative, 5 excluded, 6–9 positive, or use a per-participant median split?
- [ ] Are Hinss epochs contiguous inside a condition block? If yes, a 1 s stride is allowed; if not, workload windows stay at one per epoch (2 s).
- [ ] Confirm GAMEEMO sampling rate (assumed 128 Hz) and whether training uses the raw or preprocessed CSVs.
- [ ] Do we use Hinss `rs` (rest) epochs anywhere, such as a per-subject baseline for normalisation?
- [ ] Should ground-truth labels appear in the dashboard's session-details panel for replay, or stay offline only?
- [ ] Action expiry for a break suggestion: the example uses 2 minutes; confirm with the policy owner.

Assumptions carried in this draft: one local user, no authentication in v0.1, all joint states flagged `simulation=true`, and demographics never leave the backend.
