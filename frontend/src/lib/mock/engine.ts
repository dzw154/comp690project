/**
 * In-browser stand-in for the backend in Mock demo mode.
 *
 * It owns everything the backend is authoritative for (predictions, candidate and
 * confirmed states, persistence, eligibility, cooldowns, action outcomes, session
 * lifecycle) and emits contract-shaped events. UI components never apply policy.
 *
 * Mock-only simplification: wall-clock action lifetimes and cooldowns are divided
 * by the replay speed so accelerated demos stay short.
 */
import type {
  Action,
  ActionType,
  ConnectionStatus,
  Decision,
  JointState,
  JointStateLabel,
  Prediction,
  Preferences,
  ReplayCommand,
  Session,
  SessionEvent,
  SessionSnapshot,
  SessionSummary,
  SuppressionReason,
  Task,
  TimelinePoint,
  UserResponse,
  UserResponseKind,
} from "@/lib/contract/types";
import { ProviderError } from "@/lib/contract/types";
import type { SubscriptionHandlers } from "@/lib/provider/types";
import { MOCK_POLICY, type MockFixture, type PredictionSpec } from "./fixtures";
import { newId } from "@/lib/ids";
import { breakSuggestion } from "./suggestions";

const TICK_MS = 100;
const INTERVENTION_STATE: Partial<Record<JointStateLabel, ActionType>> = {
  productive_focus: "focus_mode",
  overload: "break_suggestion",
};

function seeded(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0xffffffff;
  };
}

export class MockSessionEngine {
  session: Session;
  private fixture: MockFixture;
  private events: SessionEvent[] = [];
  private seq = 0;
  private subscribers = new Set<SubscriptionHandlers>();
  private timer: ReturnType<typeof setInterval> | null = null;
  private lastTickWall = 0;
  private nextInterval = 0;
  private rand = seeded(42);

  private confirmed: JointStateLabel = "unknown";
  private candidate: JointStateLabel = "unknown";
  private candidateSince: number | null = null;
  private everConfirmed = false;

  private actions = new Map<string, Action>();
  private actionTimers = new Map<string, ReturnType<typeof setTimeout>[]>();
  private cooldownUntil: Partial<Record<ActionType, number>> = {};
  private manualOverrides = new Set<ActionType>();
  private latestPredictions: Partial<Record<Task, Prediction>> = {};
  private latestJointState: JointState | null = null;
  private latestDecision: Decision | null = null;
  private lastDecisionKey = "";
  private responses: UserResponse[] = [];
  private timeline: TimelinePoint[] = [];
  private stateLog: { state: JointStateLabel; startup: boolean; suppression: SuppressionReason | null }[] = [];
  private suppressedCounts: Partial<Record<SuppressionReason, number>> = {};
  private breaksShown = 0;

  private connectionDropped = false;
  private dropHandled = false;

  constructor(session: Session, fixture: MockFixture) {
    this.session = session;
    this.fixture = fixture;
  }

  // ---------------- lifecycle ----------------
  start() {
    this.setStatus("running");
    this.lastTickWall = Date.now();
    this.timer = setInterval(() => this.tick(), TICK_MS);
  }

  private tick() {
    const now = Date.now();
    const dtWall = (now - this.lastTickWall) / 1000;
    this.lastTickWall = now;
    this.expireActions(now);
    if (this.session.status !== "running") return;

    const interval = this.fixture.scenario.interval_s;
    const prevElapsed = this.session.elapsed_s;
    this.session.elapsed_s = Math.min(this.session.duration_s, prevElapsed + dtWall * this.session.replay_speed);

    const drop = this.fixture.connection_drop;
    if (drop && !this.dropHandled && this.session.elapsed_s >= drop.at_s) {
      this.dropHandled = true;
      this.simulateConnectionDrop(drop.down_wall_s);
    }

    while ((this.nextInterval + 1) * interval <= this.session.elapsed_s + 1e-9) {
      this.processInterval(this.nextInterval);
      this.nextInterval += 1;
    }
    // Emit a progress heartbeat roughly once per scenario second.
    if (Math.floor(prevElapsed) !== Math.floor(this.session.elapsed_s)) {
      this.emit("session.updated", { ...this.session });
    }
    if (this.session.elapsed_s >= this.session.duration_s) {
      this.finish("completed");
    }
  }

  private finish(status: "completed" | "stopped") {
    if (this.timer && status === "completed") {
      // keep ticking briefly so late action outcomes still resolve; expiry stops on its own
    }
    this.cancelPendingActions("Session ended before the action started.");
    for (const a of this.actions.values()) {
      if (a.action_type === "break_suggestion" && a.desired_state.break_suggestion_visible && a.status === "succeeded") {
        this.updateAction(a, { desired_state: { break_suggestion_visible: false }, allowed_responses: [] });
      }
      if (a.action_type === "focus_mode" && a.desired_state.focus_mode && a.status === "succeeded") {
        // Restore assistant-managed focus only; user changes were already recorded as overrides.
        this.updateAction(a, { desired_state: { focus_mode: false }, allowed_responses: [] });
      }
    }
    this.session.ended_at = new Date().toISOString();
    this.setStatus(status);
    // Let in-flight outcomes (e.g. reconciliation) still land for a while, then stop.
    setTimeout(() => {
      if (this.timer) clearInterval(this.timer);
      this.timer = null;
    }, 15000);
  }

  private setStatus(status: Session["status"]) {
    this.session.status = status;
    this.emit("session.updated", { ...this.session });
  }

  // ---------------- connection simulation ----------------
  private simulateConnectionDrop(downWallS: number) {
    this.connectionDropped = true;
    this.notifyConnection("disconnected");
    setTimeout(() => this.notifyConnection("reconnecting"), Math.min(2000, downWallS * 400));
    setTimeout(() => {
      this.connectionDropped = false;
      this.notifyConnection("connected");
    }, downWallS * 1000);
  }

  private notifyConnection(status: ConnectionStatus) {
    for (const s of this.subscribers) s.onConnection(status);
  }

  private assertConnected() {
    if (this.connectionDropped) {
      throw new ProviderError({ code: "network_error", message: "Not connected to the session. Try again once reconnected." });
    }
  }

  // ---------------- events ----------------
  private emit<T extends SessionEvent["type"]>(type: T, data: Extract<SessionEvent, { type: T }>["data"]) {
    this.seq += 1;
    const event = {
      seq: this.seq,
      type,
      session_id: this.session.session_id,
      scenario_time_s: this.session.elapsed_s,
      emitted_at: new Date().toISOString(),
      data: structuredClone(data),
    } as SessionEvent;
    this.events.push(event);
    if (!this.connectionDropped) for (const s of this.subscribers) s.onEvent(event);
  }

  subscribe(handlers: SubscriptionHandlers) {
    this.subscribers.add(handlers);
    handlers.onConnection(this.connectionDropped ? "reconnecting" : "connected");
    return () => {
      this.subscribers.delete(handlers);
    };
  }

  eventsAfter(afterSeq: number, limit = 500) {
    this.assertConnected();
    const items = this.events.filter((e) => e.seq > afterSeq).slice(0, limit);
    return { items, next_after_seq: items.length ? items[items.length - 1].seq : afterSeq };
  }

  snapshot(): SessionSnapshot {
    this.assertConnected();
    return structuredClone({
      session: this.session,
      latest_predictions: this.latestPredictions,
      latest_joint_state: this.latestJointState,
      latest_decision: this.latestDecision,
      active_actions: [...this.actions.values()].filter(isActive),
      manual_overrides: [...this.manualOverrides],
      last_seq: this.seq,
    });
  }

  // ---------------- interval processing ----------------
  private makePrediction(task: Task, index: number, spec: PredictionSpec | null): Prediction {
    const interval = this.fixture.scenario.interval_s;
    const t0 = index * interval;
    const base = {
      event_id: newId("prd"),
      session_id: this.session.session_id,
      seq: this.seq + 1,
      task,
      interval_index: index,
      scenario_start_s: t0,
      scenario_end_s: t0 + interval,
      source: {
        dataset_id: "mock" as const,
        source_participant_id: `mock:${task}`,
        recording_id: `mock:${this.fixture.scenario.scenario_id}:${task}`,
        window_id: `mock:${this.fixture.scenario.scenario_id}:${task}:w${index.toString().padStart(5, "0")}`,
        source_start_s: t0,
        source_end_s: t0 + interval,
      },
      model_version: "mock-0",
      preprocessing_version: "mock-0",
      produced_at: new Date().toISOString(),
    };
    if (!spec) {
      return { ...base, label: "unknown", scores: null, confidence: null, confidence_type: null, quality: "missing", quality_reason: "No window was produced for this interval." };
    }
    if (spec.quality !== "valid") {
      return { ...base, label: "unknown", scores: null, confidence: null, confidence_type: null, quality: spec.quality, quality_reason: spec.quality_reason ?? "Window failed signal-quality checks." };
    }
    const jitter = (this.rand() - 0.5) * 0.06;
    const confidence = Math.round(Math.min(0.97, Math.max(0.34, spec.confidence + jitter)) * 100) / 100;
    const classes = task === "workload" ? ["low", "medium", "high"] : ["negative", "positive"];
    const rest = (1 - confidence) / (classes.length - 1);
    const scores = Object.fromEntries(classes.map((c) => [c, Math.round((c === spec.label ? confidence : rest) * 1000) / 1000]));
    const label = confidence >= this.session.policy.confidence_gate ? spec.label : "unknown";
    return {
      ...base,
      label,
      scores,
      confidence,
      confidence_type: "calibrated_probability",
      quality: "valid",
      quality_reason: label === "unknown" ? `Model confidence ${confidence.toFixed(2)} is below the ${this.session.policy.confidence_gate.toFixed(2)} gate.` : null,
    };
  }

  private processInterval(index: number) {
    const interval = this.fixture.scenario.interval_s;
    const t0 = index * interval;
    const t1 = t0 + interval;
    const seg = this.fixture.segments.find((s) => t0 >= s.from_s && t0 < s.to_s);

    const wp = this.makePrediction("workload", index, seg?.workload ?? null);
    this.emit("prediction.created", { ...wp, seq: this.seq + 1 });
    const ep = this.makePrediction("emotion", index, seg?.emotion ?? null);
    this.emit("prediction.created", { ...ep, seq: this.seq + 1 });
    this.latestPredictions = { workload: wp, emotion: ep };

    // ---- candidate state ----
    let candidate: JointStateLabel;
    let unknownReason: string | null = null;
    let unknownKind: SuppressionReason | null = null;
    const w = wp.label;
    const v = ep.label;
    if (w === "unknown" || v === "unknown") {
      candidate = "unknown";
      const bad = [wp, ep].filter((p) => p.label === "unknown");
      if (bad.some((p) => p.quality !== "valid")) unknownKind = "invalid_input";
      else unknownKind = "low_confidence";
      unknownReason = bad
        .map((p) => `${p.task === "workload" ? "Workload" : "Emotion"}: ${p.quality === "valid" ? "not enough confidence" : p.quality === "missing" ? "no valid data" : "invalid window"}`)
        .join("; ");
      unknownReason = unknownKind === "low_confidence" ? `Not enough confidence to interpret a joint state (${unknownReason}).` : `Waiting for valid EEG data (${unknownReason}).`;
    } else if (w === "high") {
      candidate = v === "positive" ? "productive_focus" : "overload";
    } else {
      candidate = v === "positive" ? "ordinary_work" : "negative_unclear";
    }

    // ---- persistence (scenario time) ----
    const policy = this.session.policy;
    let required: number | null = null;
    let qualifying: number | null = null;
    let transitioned = false;
    if (candidate === "unknown") {
      if (this.confirmed !== "unknown") transitioned = true;
      this.confirmed = "unknown";
      this.candidateSince = null; // missing intervals reset persistence
    } else if (candidate === this.confirmed) {
      this.candidateSince = null;
    } else {
      if (this.candidate !== candidate || this.candidateSince === null) this.candidateSince = t0;
      required = INTERVENTION_STATE[candidate] ? policy.entry_persistence_s : policy.exit_persistence_s;
      qualifying = t1 - this.candidateSince;
      if (qualifying >= required) {
        this.confirmed = candidate;
        this.everConfirmed = true;
        transitioned = true;
      }
    }
    this.candidate = candidate;
    const startup = !this.everConfirmed && candidate !== "unknown";

    const js: JointState = {
      state_event_id: newId("jst"),
      session_id: this.session.session_id,
      seq: this.seq + 1,
      interval_index: index,
      workload_event_id: wp.quality === "missing" ? null : wp.event_id,
      emotion_event_id: ep.quality === "missing" ? null : ep.event_id,
      scenario_time_s: t1,
      candidate_state: candidate,
      confirmed_state: this.confirmed,
      candidate_since_s: this.confirmed === candidate ? null : this.candidateSince,
      qualifying_duration_s: this.confirmed === candidate ? null : qualifying,
      required_duration_s: this.confirmed === candidate ? null : required,
      unknown_reason: unknownReason,
      policy_version: policy.policy_version,
      simulation: true,
    };
    this.emit("joint_state.updated", js);
    this.latestJointState = js;

    this.timeline.push({
      t: t0,
      workload: wp.label as TimelinePoint["workload"],
      valence: ep.label as TimelinePoint["valence"],
      workload_conf: wp.confidence,
      valence_conf: ep.confidence,
      state: this.confirmed,
    });

    // ---- decision ----
    const d = this.decide(js, transitioned, unknownKind);
    this.stateLog.push({ state: this.confirmed, startup, suppression: d.outcome === "suppressed" ? d.suppression_reason : null });
  }

  private decide(js: JointState, transitioned: boolean, unknownKind: SuppressionReason | null): Decision {
    let outcome: Decision["outcome"];
    let suppression: SuppressionReason | null = null;
    let reason: string;
    let key: string;
    let actionType: ActionType | undefined;

    if (js.confirmed_state === "unknown" && js.candidate_state === "unknown") {
      outcome = "suppressed";
      suppression = unknownKind ?? "invalid_input";
      reason = `${js.unknown_reason ?? "Input unavailable."} New interventions are suppressed.`;
      key = `unknown:${suppression}`;
    } else if (js.candidate_state !== js.confirmed_state) {
      outcome = "waiting";
      const label = js.candidate_state.replace("_", " ");
      reason = INTERVENTION_STATE[js.candidate_state]
        ? `Candidate state detected. Waiting for ${js.required_duration_s} s of sustained state before considering an action.`
        : `Waiting for ${js.required_duration_s} s of consistent evidence before confirming the state.`;
      key = `waiting:${label}`;
    } else if (transitioned && (actionType = INTERVENTION_STATE[js.confirmed_state])) {
      const gate = this.gate(actionType);
      if (gate) {
        outcome = "suppressed";
        suppression = gate;
        reason = suppressionSentence(gate, actionType);
      } else {
        outcome = "action_requested";
        reason =
          actionType === "focus_mode"
            ? "The replay has shown sustained high workload with positive valence. Turning on in-app focus mode."
            : "The replay has shown sustained high workload with negative valence. Suggesting a short break.";
      }
      key = `transition:${js.state_event_id}`;
    } else if (js.confirmed_state === "ordinary_work") {
      outcome = "no_action";
      reason = "Ordinary working state. No intervention is needed.";
      key = "steady:ordinary_work";
    } else if (js.confirmed_state === "negative_unclear") {
      outcome = "no_action";
      reason = "Negative valence without high workload. No break is suggested based on valence alone.";
      key = "steady:negative_unclear";
    } else {
      return this.latestDecision!; // steady in an intervention state: explanation unchanged
    }

    if (key === this.lastDecisionKey && this.latestDecision) return this.latestDecision;
    this.lastDecisionKey = key;
    const decision: Decision = {
      decision_id: newId("dec"),
      state_event_id: js.state_event_id,
      outcome,
      suppression_reason: suppression,
      reason_text: reason,
      scenario_time_s: js.scenario_time_s,
    };
    if (suppression) this.suppressedCounts[suppression] = (this.suppressedCounts[suppression] ?? 0) + 1;
    this.emit("decision.created", decision);
    this.latestDecision = decision;
    if (outcome === "action_requested" && actionType) this.createAction(decision, js, actionType);
    return decision;
  }

  private gate(type: ActionType): SuppressionReason | null {
    const p = this.session.preferences;
    if (this.session.status !== "running") return "replay_paused";
    if (!p.automatic_actions_enabled) return "automation_off";
    if (this.manualOverrides.has(type)) return "manual_override";
    if (type === "focus_mode" && !p.focus_mode_enabled) return "category_disabled";
    if (type === "break_suggestion" && !p.break_suggestions_enabled) return "category_disabled";
    if ((this.cooldownUntil[type] ?? 0) > Date.now()) return "cooldown";
    if ([...this.actions.values()].some((a) => a.action_type === type && isActive(a) && a.status !== "failed")) return "already_active";
    return null;
  }

  // ---------------- actions ----------------
  private scaled(seconds: number) {
    return (seconds * 1000) / this.session.replay_speed;
  }

  private createAction(decision: Decision, js: JointState, type: ActionType) {
    const now = Date.now();
    const cooldown = now + this.scaled(this.session.policy.cooldown_s);
    this.cooldownUntil[type] = cooldown;
    const action: Action = {
      action_id: newId("act"),
      decision_id: decision.decision_id,
      action_type: type,
      status: "pending",
      reason_text: decision.reason_text ?? "",
      desired_state: type === "focus_mode" ? { focus_mode: true } : { break_suggestion_visible: true },
      idempotency_key: `${this.session.session_id}:${js.state_event_id}:${type}`,
      created_at: new Date(now).toISOString(),
      expires_at: null,
      cooldown_until: new Date(cooldown).toISOString(),
      allowed_responses: [],
      scenario_time_s: js.scenario_time_s,
      error_category: null,
      suggestion: type === "break_suggestion" ? breakSuggestion(this.breaksShown++) : null,
    };
    this.actions.set(action.action_id, action);
    this.emit("action.updated", action);

    const forced = this.fixture.adapter_outcomes?.[type as "focus_mode" | "break_suggestion"];
    const timers = [
      setTimeout(() => this.updateAction(action, { status: "running" }), 500),
      setTimeout(() => {
        if (forced === "failed") {
          this.updateAction(action, { status: "failed", error_category: "adapter_error", allowed_responses: [] });
          return;
        }
        const lifetime = type === "focus_mode" ? this.session.policy.focus_lifetime_s : this.session.policy.break_expiry_s;
        const expires = new Date(Date.now() + this.scaled(lifetime)).toISOString();
        const allowed: UserResponseKind[] = type === "focus_mode" ? ["turn_off_focus"] : ["pause_for_break", "dismiss"];
        if (forced === "uncertain") {
          this.updateAction(action, { status: "uncertain", expires_at: expires });
          this.actionTimers.get(action.action_id)?.push(
            setTimeout(() => this.updateAction(action, { status: "succeeded", allowed_responses: allowed }), 7000),
          );
          return;
        }
        this.updateAction(action, { status: "succeeded", expires_at: expires, allowed_responses: allowed });
      }, 1100),
    ];
    this.actionTimers.set(action.action_id, timers);
  }

  private updateAction(action: Action, patch: Partial<Action>) {
    Object.assign(action, patch);
    // A late outcome after the session ended is still recorded, but nothing reopens.
    const ended = this.session.status === "completed" || this.session.status === "stopped";
    if (ended && patch.status === "succeeded") {
      action.allowed_responses = [];
      action.desired_state = action.action_type === "focus_mode" ? { focus_mode: false } : { break_suggestion_visible: false };
    }
    this.emit("action.updated", action);
  }

  private cancelPendingActions(reason: string) {
    for (const a of this.actions.values()) {
      if (a.status === "pending") {
        this.actionTimers.get(a.action_id)?.forEach(clearTimeout);
        this.updateAction(a, { status: "cancelled", error_category: reason, allowed_responses: [] });
      }
    }
  }

  private expireActions(now: number) {
    for (const a of this.actions.values()) {
      if ((a.status === "succeeded" || a.status === "uncertain") && a.expires_at && Date.parse(a.expires_at) <= now && isActive(a)) {
        this.updateAction(a, {
          status: "expired",
          allowed_responses: [],
          desired_state: a.action_type === "focus_mode" ? { focus_mode: false } : { break_suggestion_visible: false },
        });
      }
    }
  }

  // ---------------- commands ----------------
  command(cmd: ReplayCommand) {
    this.assertConnected();
    const s = this.session.status;
    const invalid = () => {
      throw new ProviderError({ code: "invalid_command_for_status", message: `Cannot ${cmd} while the session is ${s}.` });
    };
    // Acknowledge asynchronously, as the backend would via session.updated.
    if (cmd === "pause") {
      if (s !== "running") invalid();
      setTimeout(() => {
        this.setStatus("paused");
        this.cancelPendingActions("Replay was paused before the action started.");
      }, 250);
    } else if (cmd === "resume") {
      if (s !== "paused") invalid();
      setTimeout(() => {
        this.lastTickWall = Date.now();
        this.setStatus("running");
      }, 250);
    } else {
      if (s !== "running" && s !== "paused") invalid();
      setTimeout(() => this.finish("stopped"), 250);
    }
  }

  updatePreferences(partial: Partial<Preferences>): Preferences {
    this.assertConnected();
    const before = this.session.preferences;
    this.session.preferences = { ...before, ...partial, slack_enabled: false };
    if (partial.focus_mode_enabled) this.manualOverrides.delete("focus_mode");
    if (partial.break_suggestions_enabled) this.manualOverrides.delete("break_suggestion");
    if (before.automatic_actions_enabled && partial.automatic_actions_enabled === false) {
      this.cancelPendingActions("Automatic actions were turned off before the action started.");
    }
    this.emit("preferences.updated", this.session.preferences);
    if (partial.automatic_actions_enabled !== undefined && partial.automatic_actions_enabled !== before.automatic_actions_enabled) {
      const on = partial.automatic_actions_enabled;
      const decision: Decision = {
        decision_id: newId("dec"),
        state_event_id: this.latestJointState?.state_event_id ?? "",
        outcome: on ? "no_action" : "suppressed",
        suppression_reason: on ? null : "automation_off",
        reason_text: on
          ? "Automatic actions are on. Earlier suppressed actions are not replayed; a new action needs a new qualifying state."
          : "Automatic actions are off. Predictions continue; new actions are suppressed.",
        scenario_time_s: this.session.elapsed_s,
      };
      this.lastDecisionKey = `pref:${decision.decision_id}`;
      this.latestDecision = decision;
      this.emit("decision.created", decision);
    }
    return { ...this.session.preferences };
  }

  respond(actionId: string, response: UserResponseKind): UserResponse {
    this.assertConnected();
    const a = this.actions.get(actionId);
    if (!a || !a.allowed_responses.includes(response)) {
      throw new ProviderError({ code: "action_not_respondable", message: "This action can no longer be answered." });
    }
    const r: UserResponse = { response_id: newId("rsp"), action_id: actionId, response, responded_at: new Date().toISOString() };
    this.responses.push(r);
    this.emit("user_response.created", r);
    if (response === "dismiss" || response === "pause_for_break") {
      this.updateAction(a, { desired_state: { break_suggestion_visible: false }, allowed_responses: [] });
      if (response === "pause_for_break" && this.session.status === "running") this.command("pause");
    } else if (response === "turn_off_focus") {
      this.updateAction(a, { desired_state: { focus_mode: false }, allowed_responses: [] });
      this.manualOverrides.add("focus_mode");
      this.session.preferences = { ...this.session.preferences, focus_mode_enabled: false };
      this.emit("preferences.updated", this.session.preferences);
    }
    return r;
  }

  // ---------------- summary ----------------
  summary(): SessionSummary {
    const interval = this.fixture.scenario.interval_s;
    const durations: Record<JointStateLabel, number> = { productive_focus: 0, overload: 0, ordinary_work: 0, negative_unclear: 0, unknown: 0 };
    let startup = 0;
    for (const s of this.stateLog) {
      if (s.startup) startup += interval;
      else durations[s.state] += interval;
    }
    const byType: SessionSummary["actions_by_type"] = {};
    for (const a of this.actions.values()) {
      const t = (byType[a.action_type] ??= { total: 0, succeeded: 0, failed: 0, uncertain: 0, cancelled: 0, expired: 0 });
      t.total += 1;
      if (a.status === "succeeded" || a.status === "expired") t.succeeded += 1;
      if (a.status === "expired") t.expired += 1;
      if (a.status === "failed") t.failed += 1;
      if (a.status === "uncertain") t.uncertain += 1;
      if (a.status === "cancelled") t.cancelled += 1;
    }
    const responses: SessionSummary["suggestion_responses"] = {};
    for (const r of this.responses) responses[r.response] = (responses[r.response] ?? 0) + 1;
    return structuredClone({
      session_id: this.session.session_id,
      scenario_id: this.session.scenario_id,
      scenario_name: this.session.scenario_name,
      data_mode: this.session.data_mode,
      status: this.session.status,
      processed_duration_s: this.stateLog.length * interval,
      duration_s: this.session.duration_s,
      state_durations_s: durations,
      startup_interval_s: startup,
      unknown_duration_s: durations.unknown,
      actions_by_type: byType,
      suggestion_responses: responses,
      suppressed_decisions: this.suppressedCounts,
      timeline: this.timeline,
      actions: [...this.actions.values()],
      model_versions: this.session.model_versions,
      policy_version: this.session.policy.policy_version,
    });
  }
}

export function isActive(a: Action): boolean {
  if (a.status === "pending" || a.status === "running" || a.status === "uncertain" || a.status === "failed") return true;
  if (a.status === "succeeded") return Object.values(a.desired_state).some(Boolean);
  return false;
}

function suppressionSentence(r: SuppressionReason, type: ActionType): string {
  const what = type === "focus_mode" ? "In-app focus mode" : "A break suggestion";
  switch (r) {
    case "automation_off":
      return `${what} would apply, but automatic actions are off.`;
    case "category_disabled":
      return `${what} would apply, but this action is disabled in preferences.`;
    case "manual_override":
      return `${what} would apply, but you turned it off manually. Re-enable it in preferences.`;
    case "cooldown":
      return `${what} was shown recently. Waiting for the cooldown to end.`;
    case "already_active":
      return `${what} is already active.`;
    case "replay_paused":
      return `${what} would apply, but the replay is paused.`;
    default:
      return `${what} was suppressed.`;
  }
}

export { MOCK_POLICY };
