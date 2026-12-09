# Project Status: start here

Dec 7, 2026. A one-page orientation for anyone new to the project. Details live in the linked docs.

## 1. What the project is

A demo **assistant that reacts to brain signals (EEG)**. It estimates two things from 2-second slices of EEG:

- **Workload**: is the person under high mental load? (from the Hinss dataset: people flying a simulated cockpit task, MATB-II, at easy / medium / difficult levels)
- **Emotion (valence)**: is their mood positive or negative? (from the GAMEEMO dataset: people playing boring, calm, horror and funny games)

It combines the two and acts:

| Workload | Mood | The assistant thinks | It does |
|---|---|---|---|
| High | Positive | "Productive focus" | Turns on **focus mode** (mutes in-app notifications) |
| High | Negative | "Overload" | Suggests a **break** ("Go for a 5-minute walk.") |
| Not high | Either | Ordinary work / negative mood | Nothing |
| Not sure | – | Unknown | Nothing, and says why |

There is no live headset: the demo **replays recorded EEG**. The two datasets come from different people, so pairing a workload recording with a mood recording is a **simulation**, and the UI says so.

## 2. System flow (simplest version)

```
Recorded EEG (Hinss, GAMEEMO)
   │  scripts/preprocess.py: clean, cut into 2 s windows, save to cache/
   ▼
Trained models (one per dataset, never mixed)
   │  scripts/run.py: train + evaluate, save to model_weights/ and results/
   ▼
Backend (FastAPI, backend/)
   │  every 2 s of "scenario time":
   │    1. take the next workload window and the next emotion window
   │    2. each model predicts → label + confidence (below 0.70 → "unknown")
   │    3. combine into a joint state (table above)
   │    4. if the state holds for 30 s → act (focus mode / break), with cooldowns and user settings
   │  sends every event to the browser as it happens (server-sent events)
   ▼
Dashboard (Next.js, frontend/)
      shows the two estimates, the joint state, a timeline, actions, and controls
```

## 3. Which models are used

| | Workload | Emotion |
|---|---|---|
| **Used in the demo** | `bp_lr`: band power of each EEG channel → logistic regression, trained for **high vs not-high** | **EEGNet**: a small neural network on the raw EEG, with calibrated confidence |
| Accuracy for a new person (balanced accuracy, chance = 0.50) | **0.67** | **0.70** |
| Why this one | Most accurate and most stable for workload; simple and fast | Most accurate for emotion; its confidence is trustworthy |
| Compared against | dummy (chance check), LDA, random forest, SVM; 3-class version (0.51, chance 0.33); EEGNet (worse, midterm) | dummy, logistic regression, LDA, random forest, SVM (best classical: 0.66) |

- Every model is tested on people it never saw during training ("leave-one-subject-out"). In the demo, a recording from person X is always scored by the model that was trained **without** X.
- The backend picks these automatically at startup from `results/` (`/api/v1/health` shows which).
- Full results, reasons and limitations: [MODEL_REPORT.md](MODEL_REPORT.md).

## 4. How the frontend works

Three pages:

| Page | What you do |
|---|---|
| `/` Setup | Pick **Mock demo** or **EEG replay**, pick a scenario, set preferences, press **Start replay** |
| `/sessions/[id]` Live session | Watch workload and emotion cards, the joint-state card, the timeline and activity feed; respond to a break suggestion (**Pause for break** / **Dismiss**); pause/resume; turn automatic actions off; open preferences |
| `/sessions/[id]/summary` Summary | Time spent in each state, actions taken, your responses |

Two modes, same screens:

| Mode | Where the events come from | Needs |
|---|---|---|
| **Mock demo** | A fake engine inside the browser (`src/lib/mock/`) that plays prepared events | Nothing but the frontend |
| **EEG replay** | The FastAPI backend at `http://localhost:8000/api/v1` (`src/lib/provider/http.ts`): REST for start/pause/preferences, a live event stream for updates | Backend running, with caches and trained models |

The frontend never decides anything itself: the backend (or the mock engine) decides states and actions; the UI only shows them and sends your clicks back.

## 5. Run the demo (backend first, then frontend)

One-time setup is in [MODEL_EVALUATION.md](MODEL_EVALUATION.md): Python env, `config.local.yaml`, `scripts/preprocess.py`, `pip install -r backend/requirements.txt`, and the two demo models:
```bash
.venv/bin/python scripts/run.py --dataset hinss --task workload_high --model bp_lr --scheme loso                          # ~2 min, CPU
.venv/bin/python scripts/run.py --dataset gameemo --task valence --model eegnet --calibrate --scheme loso --tag mps     # ~10 min on a GPU (eegnet: {device: mps} in config.local.yaml on a Mac)
```
Then:

**Terminal 1: backend** (repo root)
```bash
cd comp690project
.venv/bin/python -m uvicorn backend.main:app --port 8000
# Windows: .venv\Scripts\python -m uvicorn backend.main:app --port 8000
```
Wait for `Application startup complete`. Check it in a browser: http://localhost:8000/api/v1/health should name
`hinss-workload_high_bp_lr_loso_train-only` and `gameemo-valence_eegnet+cal_loso_train-only_mps`.

**Terminal 2: frontend** (Node 24)
```bash
cd comp690project/frontend
export PATH="/opt/homebrew/opt/node@24/bin:$PATH"     # macOS, if node --version is not v24
npm ci                                                 # first time, or after switching Node versions
npm run dev
```
Open http://localhost:3000.

Stop both with Ctrl+C. Sessions live in the backend's memory, so restarting the backend clears them.

## 6. Recording the demo video

The demo is the dashboard only. Record the browser window; no terminal needs to be visible.

**Before recording**
- Start the backend, then the frontend (Section 5), and do one full dry run.
- Chrome or Safari, window about 1440 × 900, zoom 100%, other tabs closed.
- Starting a replay asks once for notification permission. Allow it before recording (do one dry run) so the break suggestion also appears as a system notification, or block it to keep the video in-app only.
- Turn off your own system notifications (Do Not Disturb) so only the demo's appear.
- Pick replay speed **2×** on the setup page: the main scenario (220 s of recording) then takes about 1 min 50 s. Times below are scenario times; at 2× they happen at half that wall-clock time.

**Clip 1, main story: "Focus, then overload (trained models)"** (EEG replay)

| Scenario time | On screen | What to say |
|---|---|---|
| Setup | EEG replay mode, the scenario card and its source description, preferences | "Recorded EEG from two public datasets, scored by models that never saw these people. The two recordings are paired, so the combined state is simulated." |
| 0–44 s | Cards show "Unknown"; joint state Unknown with its reason | "The assistant waits for confident evidence before interpreting anything." |
| ~44 s | Workload "Not high", mood positive → "Ordinary working state" | "Light task, positive mood: no intervention." |
| 50 s | Workload switches to "High" (difficult task) | "Workload rises." |
| ~78–80 s | "Possible productive focus" → **focus mode turns on** (action panel, activity feed) | "High workload with positive mood held for 30 s: protect the focus." |
| 130 s | Mood recording switches to a negative game | "Mood turns negative while workload stays high." |
| ~158–160 s | "Possible overload" → **break suggestion** with an activity ("Go for a 5-minute walk.") | "Sustained high workload with negative mood: suggest a break." |
| After the suggestion | Click **Pause for break**: replay pauses at that point; then **Resume** | "The user stays in control." |
| End (220 s) | Summary page: time per state, actions, responses | "Every decision is logged and explained." |

**Clip 2 (optional, ~1 min): "Negative mood, light workload"** shows workload not high with negative mood, the state "Negative affect with unclear cause", and **no break**: the assistant never suggests a break on mood alone.

**Clip 3 (optional, ~1 min): controls.** In either mode, turn **Automatic actions off**: predictions keep updating and decisions are shown as suppressed. The Mock demo (no backend needed) also has fixtures for low confidence, connection loss and action failure.

Exact times can shift by a few seconds between runs; the summary page lists when each action fired.

## 7. Where things are

| Folder / file | What |
|---|---|
| `src/` | ML: data loaders, features, models, evaluation, `inference.py` (one window → prediction) |
| `scripts/` | Command-line tools: preprocess, run, run_queue, make_report, report |
| `backend/` | Replay API: `engine.py` (policy), `predictors.py` (model choice), `scenarios/*.json` |
| `frontend/` | Next.js dashboard |
| `tests/` | `test_pipeline.py`, `test_backend.py`, `test_checkpoint_resume.py` |
| `config.yaml` | All settings (window size, labels, model settings); `config.local.yaml` = your dataset paths |
| `docs/Data Model Contract.md` | **The source of truth** for data shapes, labels and the API (v0.3) |
| `docs/design.md`, `docs/dashboard-user-flow.md` | Architecture and UI behaviour |
| `docs/MODEL_REPORT.md`, `docs/model_results.md` | Model results (written analysis / generated tables) |

## 8. Status

| Part | Status |
|---|---|
| Data pipelines (both datasets, 2 s windows) | Done |
| Model training and evaluation | Done for the MVP (classical on all tasks, EEGNet on GAMEEMO) |
| Backend replay API, policy, actions | Done (one process, sessions kept in memory) |
| Frontend, both modes | Done; type-check, lint and build pass on Node 24 |
| Demo run through the HTTP API end to end (session, live stream, every page loads, summary) | Done; record the browser walkthrough as the video |
| End-to-end evaluation numbers (false triggers, latency, webhook) | Done (`scripts/eval_e2e.py`, [E2E_EVALUATION.md](E2E_EVALUATION.md)); webhook to a real Slack URL optional |
| Database / Redis / Docker / Slack | Deferred (not needed for the MVP) |

## 9. Steps left for the MVP demo and evaluation

### A. Demo video

| # | Step | Effort | Done when |
|---|---|---|---|
| A1 | Commit the current work in pieces (ML fixes · backend · frontend · docs) on a branch | 30 min | Teammates can pull one consistent version |
| A2 | Dry run on the recording laptop (Section 5): health shows both models; main scenario fires focus ~80 s and break ~160 s | 15 min | Matches the table in Section 6 |
| A3 | Record clip 1 (and optionally 2 and 3), following Section 6 | 30–60 min | Video file |
| A4 | Add captions or voice-over with the three honesty points: held-out models, simulated pairing, game-based mood labels | 30 min | Final video |

### B. Evaluation for the report

| # | Step | Status | Gives |
|---|---|---|---|
| B1 | Model metrics | Done | [MODEL_REPORT.md](MODEL_REPORT.md) |
| B2 | End-to-end replay evaluation: trigger precision/recall, false triggers per hour, onset-to-action delay, processing latency, gate sensitivity | Done | [E2E_EVALUATION.md](E2E_EVALUATION.md) |
| B3 | Webhook latency to a real endpoint: `python scripts/eval_e2e.py --set shipped --webhook-url <Slack incoming webhook> --webhook-limit 5` | Optional (local receiver measured) | Network webhook p50/p95 |
| B4 | Copy the tables and limitations into the final report | To do | Final evaluation section |

### C. Optional, only if time is left

- Raise recall without more false triggers: fewer rejected GAMEEMO windows (artifact handling), a longer stale-input bridge, or a separate gate per task (E2E_EVALUATION.md).
- EEGNet / ShallowFBCSPNet improvements on Hinss (MODEL_REPORT §4.5).
- Saving sessions across backend restarts (database).
