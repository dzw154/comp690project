# Neuroadaptive Productivity Assistant Design Document

## Purpose

Define the architecture, component responsibilities, data workflow, technology stack, and evaluation approach for an EEG-driven assistant that supports sustained productivity through adaptive workflows.

For dashboard screens, user stories, and interactive demonstration flows, see the [Dashboard User Stories and User Flow](dashboard-user-flow.md).

## Problem Statement

Sustained cognitively demanding work can involve both productive concentration and cognitive strain. A high workload estimate alone cannot distinguish between these conditions. Automatically recommending a break whenever workload rises could interrupt productive work, while simply displaying a focus score leaves the user responsible for interpreting and responding to it.

We propose an event-driven assistant that interprets workload together with affective state and translates that interpretation into appropriate actions. High workload with positive affect may justify protecting concentration; sustained high workload with negative affect may justify a micro-break suggestion. These are adaptation hypotheses, not established diagnoses of exhaustion.

The project will demonstrate a pipeline from prerecorded EEG to classification, joint-state interpretation, and workflow adaptation. Workload and emotion models will be trained on different datasets. Their combined outputs therefore support a system-level prototype, not a validated measurement of simultaneous workload and emotion in one person. Establishing reduced exhaustion or improved productivity requires a later study with live participants.

## Requirements

### P0 Must have

| ID | Requirement | Completion criterion |
| --- | --- | --- |
| P0-1 | Separate workload and emotion pipelines | Each dataset has a documented loader, preprocessing configuration, label mapping, and saved classifier. |
| P0-2 | Subject-aware evaluation | Participants are separated across training and evaluation partitions; preprocessing and model selection use training data only. |
| P0-3 | Prerecorded EEG replay | A session can start, pause, resume, and stop; predictions retain source IDs, timestamps, and model versions. |
| P0-4 | Joint-state interpretation | Explicit replay scenarios combine prediction streams and label every resulting joint state as simulated. |
| P0-5 | Controlled adaptation | Confidence, signal quality, freshness, sustained-state duration, cooldowns, and user preferences gate every action. |
| P0-6 | Demonstrable actions | The dashboard supports a dismissible micro-break suggestion and an in-app focus mode that suppresses nonessential application notifications. |
| P0-7 | User control and visibility | Users can pause adaptation, disable an action, and inspect predictions, decisions, and action outcomes. |
| P0-8 | Traceable execution | Persist predictions, state changes, action requests, and outcomes; prevent duplicate logical actions on retry. |
| P0-9 | Measurable performance | Report classifier metrics, abstention, policy metrics, latency, and resource use with the relevant limitations. |

### P1 Nice to have

| ID | Requirement | Intended benefit |
| --- | --- | --- |
| P1-1 | Opt-in Slack status integration | Demonstrate one external workflow using a connected account and expiring status updates. |
| P1-2 | Configurable adaptation preferences | Let users adjust break frequency, focus behavior, and intervention cooldowns. |
| P1-3 | Session history and export | Support review of state timelines, confidence, intervention reasons, and results. |
| P1-4 | Model comparisons | Compare the feature-based baseline with an additional classifier or compact neural network. |
| P1-5 | Intervention feedback | Record whether suggestions were accepted, dismissed, or considered unhelpful. |

### P2 Stretch goals

- Integrate live EEG through Lab Streaming Layer and validate a compatible acquisition pipeline.
- Collect synchronized workload and affect data from the same participants during realistic work.
- Personalize models and thresholds using a separate calibration session.
- Add operating-system focus controls, notification services, or environmental integrations.
- Support multiple users, remote deployment, and independently scaled inference workers.
- Evaluate productivity, perceived workload, fatigue, and interruption cost in a controlled user study.

## Assumptions

1. **Initial scope is a local, single-user research prototype.** It uses prerecorded datasets and does not require dedicated EEG hardware.
2. **The datasets remain separate.** Hinss provides workload-related task conditions; GAMEEMO provides EEG and participant affect ratings. Different channels, participants, tasks, and recording protocols prevent treating their raw signals as a unified recording.
3. **Labels are proxies with limited resolution.** Task difficulty is a workload proxy, and a game-level affect rating is not a continuously verified emotional state. We will document the exact labels and exclusions before training.
4. **Neutral affect is not assumed to be available.** The initial emotion model targets positive versus negative valence. Neutral will be added only if a defensible label definition and adequate examples are established. Uncertainty is represented as `unknown`, not as neutral.
5. **Joint replay is explicitly simulated.** A scenario manifest pairs separate recordings on a constructed timeline. It does not imply shared participants or synchronized physiological observations.
6. **Actions are optional and reversible where possible.** External integrations require a configured account and enabled action policy. In-app actions are sufficient for P0.
7. **Numeric thresholds below are initial engineering settings.** They are not measured results or validated physiological cutoffs; settings will be selected using development data and then frozen for evaluation.

## Solution

### System Overview

The system has four logical layers: data, EEG intelligence, adaptation, and presentation. EEG recordings enter separate workload and emotion pipelines. Their predictions are combined into a simulated joint state, which guides adaptive actions and is displayed in the dashboard.

#### Layered architecture

```mermaid
flowchart BT
    DATA["Data layer<br/>Hinss and GAMEEMO datasets"]
    EEG["EEG intelligence layer<br/>Signal processing and workload/emotion classification"]
    ADAPT["Adaptation layer<br/>Joint-state interpretation and adaptive actions"]
    UI["Presentation layer<br/>Next.js dashboard through FastAPI"]

    DATA --> EEG
    EEG --> ADAPT
    ADAPT --> UI
```

Each layer has one main responsibility: the data layer supplies recordings, the EEG intelligence layer produces predictions, the adaptation layer decides how to respond, and the presentation layer shows the results and provides user controls. These are logical layers within the application; they do not require separate services.

### Data Workflow

#### Dataset to dashboard

**Datasets → EEG processing → Workload/emotion classification → Joint-state interpretation → Adaptive action → Next.js dashboard**

```mermaid
flowchart TD
    DATA["Hinss and GAMEEMO datasets"]
    PROCESS["EEG processing<br/>Clean signals, create windows, extract features"]
    CLASSIFY["Workload/emotion classification<br/>Separate models for each dataset"]
    STATE["Joint-state interpretation<br/>Combine predictions in a replay scenario"]
    ACTION["Adaptive action<br/>Focus mode, break suggestion, or no intervention"]
    DASHBOARD["Next.js dashboard via FastAPI<br/>Predictions, state history, and action outcomes"]

    DATA --> PROCESS
    PROCESS --> CLASSIFY
    CLASSIFY --> STATE
    STATE --> ACTION
    ACTION --> DASHBOARD
```

1. **Load the datasets.** Replay Hinss recordings for workload estimation and GAMEEMO recordings for emotion estimation.
2. **Process EEG.** Apply dataset-specific preprocessing, divide valid recordings into windows, and extract features.
3. **Classify workload and emotion.** Each model produces its own prediction, confidence, and signal-quality status.
4. **Interpret the joint state.** Pair predictions on an explicit scenario timeline and apply confidence and sustained-state rules. This pairing is simulated because the datasets contain different participants and recording conditions.
5. **Select and execute an adaptive action.** Apply user preferences and cooldowns before enabling focus mode or suggesting a break. If evidence is insufficient or no intervention is appropriate, record that decision.
6. **Update the dashboard.** FastAPI exposes predictions, interpreted states, and action outcomes to Next.js. The dashboard updates even when no action is taken and lets the user pause adaptation or change preferences.

The diagram shows the main forward flow. Replay continues independently of dashboard rendering, and user controls return through FastAPI to the backend. Scenario time drives sustained-state duration; processing time measures runtime latency. Prerecorded samples do not change in response to an intervention, so physiological closed-loop validation remains future work.

#### Offline model development

```mermaid
flowchart LR
    H["Hinss recordings<br/>Task-condition labels"] --> HS["Split by participant"]
    G["GAMEEMO recordings<br/>Participant valence ratings"] --> GS["Split by participant"]
    HS --> WP["Workload preprocessing<br/>and feature extraction"]
    GS --> EP["Emotion preprocessing<br/>and feature extraction"]
    WP --> WT["Train and select workload model<br/>Training partitions only"]
    EP --> ET["Train and select emotion model<br/>Training partitions only"]
    WT --> WA["Versioned workload artifact<br/>Model, transforms, label map"]
    ET --> EA["Versioned emotion artifact<br/>Model, transforms, label map"]
    WA --> WR["Held-out subject evaluation<br/>Workload metrics"]
    EA --> ER["Held-out subject evaluation<br/>Emotion metrics"]
```

Split participants before generating training and evaluation windows. Fit learned transforms, feature selection, hyperparameters, and any probability calibration only within the training partitions. Keep overlapping windows and all recordings from a held-out participant outside model development. Export the full preprocessing and model configuration together to prevent training and inference mismatches.

### Runtime and Accuracy

Start with CPU-based feature extraction and a linear classifier or SVM. A neural model is optional and must justify its additional training and runtime cost. Use an initial two-second window and a one-second stride only where continuous recordings support it. Never create windows across trial boundaries or concatenate independent trials as if they were continuous. Reset temporal state at discontinuities unless a scenario explicitly defines a synthetic transition.

| Parameter | Initial setting or target | Interpretation |
| --- | --- | --- |
| Confidence gate | At least 0.70 for each model | Use validation-calibrated probabilities; otherwise treat outputs as scores and tune a score threshold. |
| Pairing tolerance | At most one configured stride | Compare scenario timestamps, not unrelated original recording clocks. |
| Stale input limit | Two configured strides | Missing, invalid, or older input produces `unknown` and resets the pending transition. |
| Entry persistence | 30 seconds of qualifying scenario time | Reduce reactions to short-lived predictions; overlapping windows are not independent evidence. |
| Exit persistence | 10 seconds of valid alternative state | Reduce state oscillation; missing data causes immediate abstention. |
| Intervention cooldown | Five minutes per action category | Prevent repeated suggestions; a new action also requires a qualifying state transition. |
| Processing latency | p95 under one second per paired interval | From window availability to persisted decision, excluding data collection and persistence duration. |
| In-app action latency | p95 under one second after eligibility | Measure from action eligibility to acknowledged application state change. |
| Replay throughput | Sustain 1x playback for one session | No continuously growing processing backlog. |

These are proposed settings and acceptance targets. Report actual measurements and hardware. Total response delay includes window acquisition, the 30-second persistence requirement, queueing, processing, and adapter latency; a one-second processing target does not imply a one-second intervention.

Classifier quality is evaluated separately for each dataset. Prioritize macro F1, balanced accuracy, and class-specific errors over raw accuracy. Compare with a majority-class baseline and a simple feature-based model. Do not promise a fixed accuracy before establishing subject-independent baselines. Confidence gating must be reported together with coverage so that abstaining on most inputs cannot make the system appear artificially accurate.

### Component Breakdown

#### Dataset adapters and preprocessing

Each adapter reads files, channel names, sampling metadata, participant IDs, sessions, trials, and labels. The workload adapter maps the selected task conditions to low, medium, and high workload proxies; resting-state data remains separate from the three task classes. The project must pin the exact Hinss release and inspect its available sessions before implementation. See the [Hinss2021 dataset documentation](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Hinss2021.html).

The emotion adapter uses participant SAM valence ratings rather than automatically assigning labels from game names. Define the positive/negative threshold and treatment of midpoint ratings before evaluation. GAMEEMO supplies 14-channel recordings and participant arousal/valence ratings; these support valence classification but do not directly label frustration or exhaustion. See the [GAMEEMO dataset record](https://data.mendeley.com/datasets/b3pn4kwpmn/3).

Use MNE-Python, SciPy, and NumPy for dataset-specific filtering, referencing, windowing, signal-quality checks, and spectral features. Candidate features include per-channel log band power and relative band power. Retain each dataset's native channel configuration. Mark unusable windows invalid rather than assigning a cognitive label. Use causal or explicitly bounded-window processing for replay; disclose any offline preprocessing that used future samples, since it limits real-time claims.

#### Classifiers and model artifacts

Each classifier returns a label, class scores or calibrated probabilities, quality status, and model version. A versioned artifact bundles the classifier, fitted transforms, expected channels and sampling rate, label map, feature definition, and training configuration. Reject incompatible input instead of silently changing feature dimensions.

Use subject-grouped validation to select the model and calibration procedure. The engine checks each model's confidence separately; it does not multiply confidences into a claimed probability of exhaustion or assume the two outputs are statistically independent.

#### Replay controller and scenario pairing

A scenario manifest names the two source recordings, their valid segments, pairing offsets, replay speed, expected policy intervals, and a reproducible seed if sampling is used. Every joint event includes `simulation=true` and preserves both source participant IDs. The scenario identifier is not a real participant identifier.

Maintain interval sequence numbers and bounded buffering for out-of-order inference results. Process a complete interval once. When an interval times out, record an unknown state; late results may be retained for analysis but cannot retroactively trigger an expired action. Accelerated replay uses simulated adapters so it cannot generate external actions at accelerated speed.

#### State interpretation and action policy

| Workload | Valence | Interpreted state | Default policy |
| --- | --- | --- | --- |
| High | Positive | Possible productive focus | Enable the configured in-app focus mode; avoid a break prompt solely because workload is high. |
| High | Negative | Possible overload or frustration | Offer a dismissible micro-break after the persistence requirement. |
| Low or medium | Positive | Ordinary working state | No automatic intervention. |
| Low or medium | Negative | Negative affect with unclear cause | Display the estimate; no automatic break based only on valence. |
| Any missing, stale, invalid, or low-confidence input | Any | Unknown | Suppress new interventions and explain the missing evidence. |

For each complete interval, the engine applies quality and confidence gates, determines the candidate state, and advances its duration using scenario time. A qualifying transition produces a proposed action. The policy then checks enabled actions, user pause state, cooldown, action expiry, and whether that desired state is already active.

Persist the transition and action intent in one transaction. Serialize updates for each replay session using a database lock and sequence check. Retain the current state, candidate state, candidate start time, latest processed interval, and cooldown expiry. Missing intervals reset candidate persistence so disconnected evidence cannot accumulate into a sustained state.

Actions have bounded lifetimes. When evidence becomes unknown, existing focus changes expire according to their configured lifetime; they are not renewed. Manual changes override assistant-managed settings. Restoration should occur only if the current setting still matches the value written by the assistant.

#### Action dispatcher and adapters

The P0 adapters create a dashboard break suggestion or update the application's own focus setting. Operating-system notification suppression is outside P0. Optional Slack integration uses the authenticated user's profile API and an expiring neutral status such as “Focusing”; it does not publish inferred emotional state. Slack status updates require a suitable user token and `users.profile:write` scope, as documented in [users.profile.set](https://docs.slack.dev/reference/methods/users.profile.set/).

A dispatcher reads pending outbox rows and submits action IDs to Celery. Workers fetch the persisted request, recheck freshness and user controls, and atomically claim execution. Use a unique key derived from session, transition, and action type. Record pending, running, succeeded, failed, expired, cancelled, or uncertain status.

Use bounded retries with backoff for transient failures. A retry must reuse the same logical action ID. Celery supports configurable acknowledgement and retry behavior, but tasks still require application-level idempotency; see the [Celery task guidance](https://docs.celeryq.dev/en/stable/userguide/tasks.html). If an external request times out after a possible success, reconcile the remote desired state when possible instead of blindly repeating a non-idempotent action. Do not claim exactly-once external execution.

#### API and dashboard

FastAPI exposes session controls, preferences, current state, history, and action outcomes. Server-sent events provide ongoing dashboard updates, while REST endpoints return authoritative snapshots and history. The browser never connects directly to Redis or receives integration credentials.

The dashboard displays workload and valence estimates, confidence, signal validity, replay position, simulated joint states, and the reason for each action or suppression. A visible pause control stops new actions. Dismissing a suggestion is recorded without implying that it changed the person's physiological state.

### Data Contracts and Storage

| Record | Required fields |
| --- | --- |
| Prediction | Event ID, replay session, scenario interval, source dataset and participant, recording and window IDs, source timestamps, scenario timestamps, model and preprocessing versions, label, score vector, confidence type, signal quality. |
| Joint state | State-event ID, workload and emotion event IDs, scenario time, interpreted state, validity, persistence duration, policy version, `simulation` flag. |
| Action request | Action ID, transition ID, action type, reason, desired state, idempotency key, creation and expiry times, status. |
| Action outcome | Action ID, attempt number, start and finish times, result, error category, optional external reference. |
| Session configuration | Scenario manifest, replay speed, model versions, thresholds, action preferences, pause state. |

Store raw EEG and model artifacts in local versioned directories; queues carry references and compact metadata rather than raw arrays. Store predictions, configurations, state transitions, the action ledger, and outbox in PostgreSQL. Use unique constraints for event IDs and action keys. Keep credentials outside the repository and redact them from logs. Raw EEG stays local in the initial design.

## Tech Stack

| Area | Proposed technology | Role |
| --- | --- | --- |
| EEG processing | Python, MNE-Python, SciPy, NumPy | Dataset loading, signal processing, windowing, and features. |
| Model development | Scikit-learn | Initial classifiers, grouped evaluation, and calibration. |
| Optional deep learning | PyTorch | Additional models if feature-based baselines justify expansion. |
| Backend API | FastAPI, Pydantic | Validated contracts, session controls, REST, and SSE. |
| Background execution | Celery | Asynchronous inference and action jobs. |
| Messaging | Redis | Celery broker and best-effort dashboard event fan-out. |
| Persistent storage | PostgreSQL, SQLAlchemy, Alembic | Durable events, policy state, action ledger, and schema migrations. |
| Frontend | Next.js, React, TypeScript, Tailwind CSS | Dashboard and user controls. |
| Visualization | Recharts | State timelines, confidence, and historical summaries. |
| External integration | Slack Web API | Optional expiring status updates. |
| Local deployment | Docker Compose | Reproducible API, workers, frontend, Redis, and database services. |
| Monitoring | Structured logs and application metrics | Latency, failures, queues, signal quality, and interventions. |

Pin dependency versions in lockfiles during implementation. Training runs outside the request path; deployment loads exported model artifacts. A GPU is optional for model development, not a prerequisite for the baseline prototype.

## Evaluation Metrics

### Classifier evaluation

Use held-out participants, preferably leave-one-subject-out or grouped outer folds. Perform model selection inside the training participants. Report each dataset separately, including subject counts, class support, split definitions, preprocessing, and label mapping. Confidence intervals should resample participants rather than treating correlated EEG windows as independent observations.

| Metric | Definition or reporting method | Why it matters |
| --- | --- | --- |
| Macro F1 | Unweighted mean of class F1 scores | Prevents a common class from dominating the result. |
| Balanced accuracy | Mean recall across classes | Summarizes performance under class imbalance. |
| Per-class precision and recall | Include a confusion matrix and class support | Reveals errors such as missing high workload or overpredicting negative valence. |
| Overall accuracy | Correct predictions divided by all labeled predictions | Familiar secondary measure; interpret alongside imbalance-aware metrics. |
| Calibration | Brier score and reliability plot for probabilistic models | Checks whether confidence supports threshold decisions. |
| Coverage and selective error | Fraction accepted by the confidence gate, plus error among accepted predictions | Shows the tradeoff between abstaining and making unreliable predictions. |
| Subject variability | Per-subject results and participant-level confidence intervals | Exposes performance that depends heavily on particular participants. |

Report classifier metrics before confidence filtering as well as after filtering. Do not calculate a joint cognitive-state accuracy by multiplying the classifiers' accuracies: the datasets provide no shared ground truth for that claim.

### Adaptation and runtime evaluation

Define expected action intervals in a scenario manifest before scoring. These labels express intended policy behavior, not true exhaustion. Match actions one-to-one to eligible intervals using a declared delay tolerance; unmatched actions are false triggers and unmatched eligible intervals are misses.

| Metric | Definition | Initial objective |
| --- | --- | --- |
| Trigger precision | Matched intended actions divided by all emitted actions | At least 95% on declared replay scenarios. |
| Trigger recall | Eligible intervals with a matched action divided by all eligible intervals | At least 90% on the same scenarios. |
| False triggers per hour | Unmatched actions divided by replay duration in hours | At most one per scenario hour; always report scenario duration. |
| Decision latency | Window availability to persisted decision, p50 and p95 | p95 below one second at 1x replay. |
| Eligibility-to-action latency | Policy eligibility to acknowledged action, p50 and p95 | p95 below one second for in-app actions; report external adapters separately. |
| Onset-to-action delay | Scenario-state onset to action | Report separately; includes persistence and acquisition delays. |
| Replay lag and throughput | Processing position relative to scenario clock; intervals processed per second | Sustain 1x playback without increasing backlog. |
| Action success rate | Successfully acknowledged actions divided by eligible attempted actions | Report by adapter with failures and uncertain outcomes separated. |
| Duplicate logical actions | Repeated actions for the same transition and action key | Zero in the evaluated runs. |
| Abstention and suppression | Unknown time fraction and counts by suppression reason | Explain missing data, low confidence, cooldowns, and user controls. |
| Resource use | Peak memory and average and peak CPU; GPU if applicable | Establish the hardware needed for local execution. |

The numeric objectives are provisional engineering goals. Use both deterministic policy scenarios and classifier-driven replay, and report them separately so perfect rule execution is not mistaken for accurate state estimation. No replay metric establishes an improvement in health, exhaustion, or real-world productivity.

## Deployment and Monitoring

### Local deployment

Run the frontend, FastAPI service, inference workers, action worker, Redis, and PostgreSQL with Docker Compose. Mount datasets read-only, load versioned model artifacts at startup, and persist the database on a local volume. Keep broker and database ports internal to the deployment; expose only the application interfaces needed locally.

Start with one active replay session and bounded inference concurrency. Separate action jobs from inference jobs so external API delays do not consume the processing capacity needed for EEG. The outbox dispatcher periodically reconciles pending action intents. On restart, expire obsolete work and restore session state from the database; require replay to resume explicitly rather than unexpectedly executing old interventions.

A release records dependency versions, database migration, model versions, preprocessing definitions, policy version, and evaluation summary. Begin with simulated adapters, then enable in-app actions. Enable Slack only after the account is configured and the user selects it. Rollback restores the prior application, model, and policy combination while preserving the action audit history.

### Monitoring and failure behavior

| Signal | Monitoring approach | Response |
| --- | --- | --- |
| API or worker unavailable | Health endpoint and worker heartbeat | Show degraded status and suspend new action dispatch when required components are unavailable. |
| Increasing queue age or replay lag | Track oldest pending job and scenario lag | Pause replay or slow ingestion; discard expired action requests. |
| Missing or invalid EEG | Track invalid-window rate and missing pairs | Emit unknown state and suppress new interventions. |
| Low model confidence | Track score distributions and coverage by model | Surface uncertainty; review offline without automatically changing thresholds. |
| External action failures | Track errors, timeouts, rate limits, and retries | Back off, bound retries, and disable a repeatedly failing adapter for the session. |
| Lost dashboard subscription | Detect SSE disconnect and reconnect | Reload persisted state and history; do not rely on missed Pub/Sub messages. |
| Database unavailable | Monitor connection and write failures | Stop action execution because intent and outcomes cannot be recorded reliably. |
| Unexpected intervention frequency | Track actions per hour and suppression counts | Pause the affected policy and inspect its decisions. |

Use structured logs with session, interval, event, and action IDs so a displayed intervention can be traced to its source predictions and policy decision. Record operational failures without logging tokens or raw EEG. A future remote deployment will additionally require authenticated user access, per-user authorization, secure transport, and an explicit data-retention policy.

## Design Limits and Future Validation

The main uncertainty is scientific generalization, not event delivery. Independently trained models may respond to overlapping EEG features, and their datasets do not establish how workload and emotion coexist within one person. Positive valence does not prove productive focus; negative valence under high workload does not prove exhaustion.

The current deliverable should establish that the two classifiers can be evaluated reproducibly and that a transparent adaptation policy can turn their outputs into controlled, traceable actions. Validating the intended human benefit requires synchronized measurements, compatible live preprocessing, participant feedback, and a study comparing adaptive assistance with an appropriate baseline.
