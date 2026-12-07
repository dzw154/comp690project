# Dashboard User Stories and User Flow

## Purpose

Define the screens, user stories, interactions, and demonstration flow that form the baseline for implementing the neuroadaptive assistant frontend.

This document complements the [system design](design.md). Record shapes and API payloads are fixed in the [Data Model Contract v0.3](Data%20Model%20Contract.md). It describes what a person should see and do when trying the assistant through the Next.js dashboard. The initial experience uses prerecorded EEG replay; the viewer is observing dataset predictions, not having their own brain activity measured.

## Experience and Scope

The primary user is a project evaluator or developer who wants to select a scenario, watch workload and emotion estimates change, understand an adaptive action, and control the session.

The core journey is:

**Open dashboard → Select scenario → Start replay → Observe predictions → Review an adaptive action → Pause or continue → Review session summary**

P0 includes scenario selection, a running dashboard, in-app focus mode, dismissible break suggestions, replay controls, automatic-action controls, and a summary of the current session. P1 adds a browsable session history, export, configurable thresholds, optional feedback ratings, and Slack integration. Live EEG, account management, and operating-system focus controls are outside this frontend baseline.

Provide two clearly labeled data modes:

| Mode | Source | Intended use |
| --- | --- | --- |
| EEG replay | Predictions from the trained models on prerecorded Hinss and GAMEEMO windows, served by the FastAPI backend (`/api/v1`) | Demonstrate the integrated processing pipeline. Joint states remain simulated combinations of separate recordings. Each recording is scored by the model that never saw that participant. |
| Mock demo | Prepared prediction and action events generated in the browser (`frontend/src/lib/mock/`) | Develop and demonstrate frontend behavior without the backend. No classifier performance claims. |

Show the selected mode throughout the session. Mock demo runs locally with simulated actions and must never call an external integration. In both modes, retain a visible “Simulated joint state” label. Use “Recorded workload” or “Workload estimate,” rather than “Your workload.”

## User Stories

| ID | Priority | User story | Observable outcome |
| --- | --- | --- | --- |
| US-01 | P0 | As a viewer, I want to understand what the dashboard is showing before I start. | The setup screen explains prerecorded replay, simulated joint states, and the selected data mode. |
| US-02 | P0 | As a viewer, I want to choose a scenario and start it easily. | A scenario card shows its purpose and duration; Start opens one session with a visible playback position. |
| US-03 | P0 | As a viewer, I want to see workload and emotion estimates separately. | Separate cards show the labels, available confidence information, and whether the data is current. |
| US-04 | P0 | As a viewer, I want to understand how predictions lead to a decision. | The interpreted state and action explanation show why the assistant acted or is waiting. |
| US-05 | P0 | As a viewer, I want productive focus to be protected. | A sustained qualifying state activates in-app focus mode without hiding important controls or errors. |
| US-06 | P0 | As a viewer, I want to respond to a break suggestion. | I can pause for a break or dismiss the suggestion; the outcome appears in the activity feed. |
| US-07 | P0 | As a viewer, I want to pause playback without losing my place. | Pause freezes replay time; Resume continues the same session. |
| US-08 | P0 | As a viewer, I want predictions to continue while automatic actions are off. | Turning automatic actions off leaves replay and visualization running, with suppressed decisions explained. |
| US-09 | P0 | As a viewer, I want uncertainty and connection issues to be visible. | Unknown or stale states have explicit text and never appear as confident current predictions. |
| US-10 | P0 | As a viewer, I want to review what happened after a session. | The summary shows duration, state distribution, actions, responses, and unknown intervals. |
| US-11 | P1 | As a returning viewer, I want to compare previous sessions. | A history page opens saved summaries and provides export. |
| US-12 | P1 | As a viewer, I want to try Slack status adaptation after connecting my account. | The integration shows connection and enabled status separately and reports actual action outcomes. |

**Status (Dec 7, 2026):** US-01 to US-10 are implemented in Mock demo and EEG replay. US-11 and US-12 are not started.

## Screens and Navigation

Use one main dashboard experience with a short setup step. Preferences live in a drawer so the viewer can adjust controls without leaving the session.

| Screen | Suggested route | Main content | Primary action |
| --- | --- | --- | --- |
| Session setup | `/` | Data mode, scenario cards, scenario details, enabled in-app actions | Start replay |
| Active session | `/sessions/[id]` | Replay controls, prediction cards, joint state, timeline, action panel, activity feed | Pause replay or Resume replay |
| Session summary | `/sessions/[id]/summary` | Session outcome, state durations, action counts, responses, timeline | Run again or Choose another scenario |
| Preferences drawer | Within setup and active session | Automatic actions, break suggestions, in-app focus toggle | Apply preferences |
| Session history | `/history` — P1 | Previous sessions and filters | Open summary |

A direct link to an unknown session displays “Session not found” with a return-to-setup action. Refreshing an existing session reloads its actual status; it does not start a new session or replay completed actions.

### Dashboard Layout

```text
Scenario name          EEG replay / Mock demo          Connection status
Replay position        Pause / Resume        End session
Automatic actions On / Off                    Preferences

[ Workload estimate ]  [ Emotion estimate ]  [ Interpreted state ]

State timeline                              Current action or decision
Workload and valence over replay time        Why it happened
Action markers and unknown intervals        Available response controls

Activity feed
Time | State or action | Reason | Outcome
```

On smaller screens, stack prediction cards, the current action, the timeline, and the activity feed. Keep replay and automatic-action controls near the top. Detailed model versions and source identifiers belong in an expandable session-details panel.

### Component Responsibilities

| Component | Display and behavior |
| --- | --- |
| Session header | Scenario, data mode, replay status, connection status, elapsed and total scenario time. |
| Replay controls | Start, pause, resume, and end; disable repeated submissions while a command is pending. |
| Workload card | Low, medium, high, not high (binary model), or unknown; model confidence when meaningful; last update. |
| Emotion card | Positive valence, negative valence, or unknown; do not substitute a neutral label for missing evidence. |
| Joint-state card | Possible productive focus, possible overload, ordinary working state, negative affect with unclear cause, or unknown. Always marked as simulated. |
| State timeline | Shared replay-time axis, workload and valence tracks, unknown gaps, and selectable action markers. |
| Action panel | Pending, active, completed, suppressed, or failed action with a plain-language reason and relevant controls. |
| Activity feed | State transitions, action lifecycle changes, user responses, and important connection events. Avoid a new visible row for every EEG window. |
| Preferences drawer | Enable or disable supported action categories. Numerical threshold editing is P1; P0 shows configured policy values as read-only details. |
| Session summary | Read-only view of the completed or stopped session, including limitations of simulated results. |

Use textual states alongside colors. A percentage is labeled “Model confidence,” never “Accuracy.” If the model returns an uncalibrated score, label it “Model score” and explain it in details instead of displaying it as a probability.

## Main User Flow

```mermaid
flowchart TD
    OPEN["Open dashboard"] --> SELECT["Choose mode and scenario"]
    SELECT --> START["Start replay"]
    START --> OBSERVE["Observe workload, emotion, and interpreted state"]
    OBSERVE --> DECISION{"Adaptive decision"}
    DECISION -->|"Protect focus"| FOCUS["Show in-app focus mode"]
    DECISION -->|"Suggest a break"| BREAK["Show dismissible suggestion"]
    DECISION -->|"Wait or abstain"| WAIT["Explain why no action is taken"]
    BREAK --> RESPONSE{"User response"}
    RESPONSE -->|"Dismiss"| OBSERVE
    RESPONSE -->|"Pause for break"| PAUSE["Pause replay"]
    PAUSE -->|"Resume"| OBSERVE
    FOCUS --> OBSERVE
    WAIT --> OBSERVE
    OBSERVE -->|"End or recording finishes"| SUMMARY["Review session summary"]
    SUMMARY --> SELECT
```

### Flow 1 Start a Replay

1. The viewer opens the setup screen and selects **EEG replay** or **Mock demo**.
2. The viewer selects a scenario and sees its description, duration, and available actions. In EEG replay mode, source details identify Hinss and GAMEEMO separately.
3. Initial proposed defaults enable in-app focus mode and break suggestions. External integrations remain off. The viewer can change these preferences before starting.
4. The viewer selects **Start replay**. Show “Preparing session” and disable Start until the request resolves.
5. After successful creation, navigate to the active session and show “Waiting for predictions.” Do not populate cards with invented initial values.
6. As events arrive, update the cards, timeline, and current decision. Keep the distinction between a candidate state and a confirmed sustained state visible in the action explanation.

If startup fails, preserve the selected scenario and preferences, show a specific recoverable error, and offer Retry. A retry must not create a second session if the first request succeeded but its response was lost.

### Flow 2 Observe Focus Protection

1. The viewer sees high workload and positive valence in the replay.
2. The joint-state panel shows “Possible productive focus.” The action panel explains that the system is waiting for the configured sustained-state requirement.
3. When the backend confirms eligibility and execution, display “In-app focus mode is on” and record the action in the feed.
4. Suppress nonessential application toasts while keeping the timeline, break suggestions, connection warnings, and user controls accessible.
5. The viewer can turn focus mode off. Record this as a manual override and do not immediately switch it back on from the same state event. For the baseline, automatic focus remains disabled until the viewer enables that preference again.

Do not show focus mode as active while its request is only pending. This feature controls this application's notifications; the label must not imply that system-wide notifications were disabled.

### Flow 3 Respond to a Break Suggestion

1. The replay shows sustained high workload with negative valence and satisfies the action policy.
2. The action panel displays “Consider a short break” with a reason such as “The replay has shown sustained high workload with negative valence” and a concrete activity from `Action.suggestion` (for example “Go for a 5-minute walk.”). If the viewer allowed browser notifications when starting the replay, the suggestion also appears as a system notification; the in-app panel always appears.
3. Provide **Pause for break** and **Dismiss**. Use a non-blocking panel rather than a modal that interrupts the whole dashboard.
4. **Pause for break** records acceptance and requests a replay pause. After acknowledgement, freeze the replay clock and show **Resume replay**. New adaptive actions are blocked while replay is paused.
5. **Dismiss** removes the active suggestion and records the response. Replay continues, and the policy cooldown prevents an immediate repeat.
6. If the viewer does nothing, the suggestion remains until its backend-provided expiry. Do not create multiple copies of the same suggestion.

A break timer is optional P1. Accepting or dismissing a suggestion does not change the model's state estimate or prove that fatigue improved. Resuming prerecorded data continues the recording from the paused position.

### Flow 4 Control Replay and Automatic Actions

| Control | Replay and predictions | New automatic actions | Existing actions |
| --- | --- | --- | --- |
| Pause replay | Freeze scenario time and new replay windows after acknowledgement | Block new actions and cancel unstarted pending actions | Preserve visible status; bounded action lifetimes still expire. |
| Resume replay | Continue the same session and position | Reevaluate eligibility; respect the separate automatic-action setting | Do not replay completed actions. |
| Automatic actions Off | Continue replay and visualizations | Suppress new actions and cancel unstarted pending actions | Let active changes expire or allow explicit manual reversal. |
| Automatic actions On | Continue replay | Reevaluate current valid evidence; do not execute a backlog of suppressed actions | Respect cooldowns and manual overrides. |
| End session | Stop replay and retain its record | Cancel unstarted work | Close suggestions; restore assistant-managed focus only if the user has not changed it. |

Replay control, automatic-action preference, and connection status are separate states. Label them separately. A frozen replay must not show a running persistence countdown. In EEG replay mode, action expiry uses backend-provided real-time deadlines; mock mode should simulate the same distinction between replay time and action lifetime.

Controls show a pending state until acknowledged. If a command fails, keep the last confirmed value and show an inline error. Do not claim that automation is off solely because the user clicked a switch while disconnected. An action already executing may still complete; show its actual outcome.

### Flow 5 Review and Restart

1. When the recording finishes or the viewer ends it, show “Completed” or “Stopped early” and open the summary after the server confirms the session status.
2. Display processed replay duration, time by interpreted state, unknown duration, emitted actions by type, successes and failures, and accepted or dismissed suggestions.
3. Calculate state durations from scenario intervals, not numbers of overlapping windows. Include unknown time in the displayed distribution and label any omitted startup interval.
4. Keep late action outcomes visible if an in-flight request finishes after the replay stops.
5. **Run again** creates a new session with fresh counters using the same scenario and selected preferences. **Choose another scenario** returns to setup.

Do not show an “Exhaustion reduced” score or claim improved productivity. Model evaluation metrics may appear in P1 as separately labeled offline results, not as a live accuracy score.

## Dashboard Demonstration Walkthrough

Use a prepared three-minute **Mock demo** scenario for frontend development. The example assumes the proposed 30-second entry requirement, 10-second exit requirement, and five-minute cooldown per action category. Fixture events explicitly define candidate states, confirmed states, and action times; these settings are not hardcoded in UI components.

| Replay time | Prepared input | Expected experience |
| --- | --- | --- |
| 0–20 seconds | Medium workload and positive valence | Predictions appear; the assistant explains that no intervention is needed. |
| 20–60 seconds | High workload and positive valence | The dashboard shows a possible focus state; an in-app focus action arrives around 50 seconds after sufficient persistence. |
| 60–100 seconds | High workload and negative valence | The dashboard shows the transition and waiting reason; a break suggestion arrives around 90 seconds if enabled. |
| 100–120 seconds | Missing or low-confidence input | Show unknown state or insufficient confidence, stop pending persistence, and do not emit a new intervention. |
| 120–180 seconds | Medium workload and positive valence | Show recovery of usable predictions and the policy transition back to ordinary work; finish with a summary. |

For the initial walkthrough, dismiss the break suggestion and let the session finish. On a second run, select **Pause for break**, verify the playback position stays fixed, then resume. On another run, turn automatic actions off and observe that predictions continue while decisions are marked as suppressed.

EEG replay scenarios shipped with the backend (`backend/scenarios/`):

| Scenario | Predictor | Expected experience |
| --- | --- | --- |
| Focus, then overload (trained models) | Trained fold models, gate 0.70 | Light MATB workload with positive valence (ordinary work), then difficult MATB → focus mode around 80 s; valence switches to a negative game → break suggestion around 160 s. |
| Negative valence, light work (trained models) | Trained fold models, gate 0.70 | Negative valence with light workload: the state is “negative affect with unclear cause” and no break is suggested. |
| Focus, then overload (stub) | True label + noise, gate 0.70 | Policy check with the contract timing: focus around 50 s, break around 90 s. Not a model result. |

Trained-model timings vary with the predictions; the summary marks each declared expected action as matched or not.

Also provide selectable mock scenarios for **low confidence**, **connection loss and recovery**, and **action failure**. Their purpose is to make frontend states reviewable. Real EEG replay may produce different predictions and timings; the interface must display actual events rather than force this demonstration sequence.

## Empty States and Recovery

| Situation | User-facing message | Behavior and available action |
| --- | --- | --- |
| No scenario selected | “Choose a scenario to begin.” | Disable Start until a valid selection is available. |
| No scenarios available | “No replay scenarios are available.” | Offer Refresh; allow a separately labeled mock demo if configured. |
| Loading session | “Preparing replay…” | Show placeholders and prevent duplicate Start requests. |
| Awaiting first prediction | “Waiting for EEG predictions.” | Keep values empty, with no implied normal or low state. |
| Low confidence | “Not enough confidence to interpret a joint state.” | Show each model's available estimate and uncertainty; suppress new actions. |
| Missing or invalid input | “Waiting for valid EEG data.” | Mark the affected estimate unknown; do not reuse its previous value as current. |
| Connection lost | “Connection lost. Showing the last received data.” | Show the last update time; disable controls requiring acknowledgement. Do not imply the backend has stopped. |
| Reconnecting | “Reconnecting…” | Fetch a fresh session snapshot and missing events before restoring live status. |
| Action failed | “The action could not be completed.” | Show the reason and whether a backend retry is pending; do not show success styling. |
| Action outcome uncertain | “The action outcome is not yet confirmed.” | Wait for reconciliation; avoid a manual Retry button that could duplicate it. |
| Session unavailable | “Session not found.” | Offer Back to setup. |

When replay is deliberately paused, show “Paused at …” rather than treating the lack of new EEG events as a connection failure. Connection health is determined separately. Historical values may remain visible during an outage only when clearly marked as last received.

## Frontend Data and State Baseline

The backend is authoritative for predictions, candidate and confirmed states, persistence, eligibility, cooldowns, action outcomes, and session lifecycle. The frontend renders those decisions and sends user commands. It must not independently infer overload, enforce policy from confidence values, or fire an action because a chart crossed a threshold.

The UI-facing groups below are implemented; their exact fields are defined in the [Data Model Contract v0.3](Data%20Model%20Contract.md):

| Data group | Fields the frontend needs |
| --- | --- |
| Session | ID, scenario name and ID, data mode, replay status, elapsed and total scenario seconds, simulation flag, selected preferences. |
| Prediction | Event ID, scenario timestamp, workload or emotion label, confidence value and type, validity, received timestamp. |
| Interpretation | Candidate state, confirmed state, reason, qualifying duration, required duration, unknown reason when applicable. |
| Action | Action ID, type, lifecycle status, reason, created and expiry times, cooldown-until value, allowed user responses. |
| User controls | Confirmed automatic-action setting, enabled categories, replay status, manual overrides, pending commands. |
| Connection | Connected or reconnecting status, last update time, last event cursor or sequence. |
| Summary | Processed duration, state durations, unknown duration, action counts and outcomes, suggestion responses. |

Use a shared data-provider interface for **mock demo** and **backend replay** so screens and components are reused. The mock provider emits deterministic fixtures; the backend provider loads a session snapshot, subscribes to updates, and sends commands. Keep model-specific and integration details outside presentation components.

Deduplicate incoming events by ID and order them by sequence or scenario time. On reconnect, load authoritative state and recover missed history. Repeated snapshots must not show a break suggestion twice or restart a completed action. Batch chart updates if necessary while preserving incoming events in application state. Opening a historical timeline marker must not replace the live current-state cards without an explicit history-view indicator.

Navigating away or closing the tab does not imply End session. Returning reloads the existing session. In the MVP backend, the replay continues while the dashboard is closed, and sessions live in the backend's memory: restarting the backend loses them (the dashboard then shows “Session not found”). State that behavior near session controls. Mock demo is local and may reset on a full reload, with that limitation clearly labeled.

## Interaction and Accessibility Baseline

- Use native buttons and labeled controls with visible keyboard focus. The preferences drawer returns focus to its opener when closed.
- Pair state colors with text and icons. Unknown must look distinct from ordinary work.
- Keep pause, automation, and dismiss controls reachable without interacting with a chart.
- Announce significant action changes and connection failures accessibly; avoid announcing every incoming prediction.
- Provide text summaries or tabular details for chart values and action markers.
- Avoid flashing updates and unnecessary animation. Honor reduced-motion preferences.
- Preserve scroll position while events arrive and let the user inspect earlier activity without being forced back to the latest entry.

## Frontend Delivery Baseline

The first frontend increment should support the complete mock-demo journey: select a scenario, observe separate predictions and a simulated joint state, see focus protection and a break suggestion, exercise independent replay and automatic-action controls, and review the summary. Empty, uncertain, disconnected, and failed-action states should be available through fixtures.

**Status:** both increments are implemented. The mock-demo journey runs entirely in the browser, and the same components run against the FastAPI replay service through the HTTP/SSE provider using the contract's snapshot, event, and command shapes. P1 features follow after this core journey works with backend replay. The detailed model and policy evaluation remains in the [system design](design.md); this document defines the visible product behavior for implementation and review.
