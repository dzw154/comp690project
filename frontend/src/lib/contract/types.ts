/**
 * UI-facing types for Data Model Contract v0.1 (docs/Data Model Contract.md).
 * Keys are snake_case to match API payloads exactly. Nullable fields are
 * always present with `null`, never omitted.
 */

// ---------- Enumerations ----------
export type DatasetId = "hinss2021" | "gameemo";
export type Task = "workload" | "emotion";
/** `not_high` (contract v0.3, additive): produced by the binary high-workload model, which only separates "high" from everything else. */
export type WorkloadLabel = "low" | "medium" | "high" | "not_high" | "unknown";
export type ValenceLabel = "positive" | "negative" | "unknown";
export type JointStateLabel =
  | "productive_focus"
  | "overload"
  | "ordinary_work"
  | "negative_unclear"
  | "unknown";
export type Quality = "valid" | "invalid" | "missing";
export type ConfidenceType = "calibrated_probability" | "score";
export type DataMode = "eeg_replay" | "mock";
export type SessionStatus = "created" | "running" | "paused" | "completed" | "stopped" | "failed";
export type ActionType = "focus_mode" | "break_suggestion" | "slack_status";
export type ActionStatus =
  | "pending"
  | "running"
  | "succeeded"
  | "failed"
  | "expired"
  | "cancelled"
  | "uncertain";
export type DecisionOutcome = "no_action" | "waiting" | "action_requested" | "suppressed";
export type SuppressionReason =
  | "replay_paused"
  | "automation_off"
  | "category_disabled"
  | "cooldown"
  | "already_active"
  | "low_confidence"
  | "stale_input"
  | "invalid_input"
  | "manual_override";
export type UserResponseKind = "pause_for_break" | "dismiss" | "turn_off_focus" | "unhelpful";

// ---------- Runtime records ----------
export interface PredictionSource {
  dataset_id: DatasetId | "mock";
  source_participant_id: string;
  recording_id: string;
  window_id: string;
  source_start_s: number | null;
  source_end_s: number | null;
}

export interface Prediction {
  event_id: string;
  session_id: string;
  seq: number;
  task: Task;
  interval_index: number;
  scenario_start_s: number;
  scenario_end_s: number;
  source: PredictionSource;
  label: WorkloadLabel | ValenceLabel;
  scores: Record<string, number> | null;
  confidence: number | null;
  confidence_type: ConfidenceType | null;
  quality: Quality;
  quality_reason: string | null;
  model_version: string;
  preprocessing_version: string;
  produced_at: string;
}

export interface JointState {
  state_event_id: string;
  session_id: string;
  seq: number;
  interval_index: number;
  workload_event_id: string | null;
  emotion_event_id: string | null;
  scenario_time_s: number;
  candidate_state: JointStateLabel;
  confirmed_state: JointStateLabel;
  candidate_since_s: number | null;
  qualifying_duration_s: number | null;
  required_duration_s: number | null;
  unknown_reason: string | null;
  policy_version: string;
  simulation: true;
}

export interface Decision {
  decision_id: string;
  state_event_id: string;
  outcome: DecisionOutcome;
  suppression_reason: SuppressionReason | null;
  reason_text: string | null;
  scenario_time_s: number;
}

export interface Action {
  action_id: string;
  decision_id: string;
  action_type: ActionType;
  status: ActionStatus;
  reason_text: string;
  desired_state: Record<string, boolean>;
  idempotency_key: string;
  created_at: string;
  expires_at: string | null;
  cooldown_until: string | null;
  allowed_responses: UserResponseKind[];
  /** UI convenience: scenario time the action was created (for timeline markers). */
  scenario_time_s: number;
  error_category: string | null;
  /** Break suggestions only: what to do during the break, e.g. "Go for a 5-minute walk." (additive, v0.1.1) */
  suggestion?: string | null;
}

export interface UserResponse {
  response_id: string;
  action_id: string;
  response: UserResponseKind;
  responded_at: string;
}

export interface Preferences {
  automatic_actions_enabled: boolean;
  focus_mode_enabled: boolean;
  break_suggestions_enabled: boolean;
  slack_enabled: boolean;
}

export const DEFAULT_PREFERENCES: Preferences = {
  automatic_actions_enabled: true,
  focus_mode_enabled: true,
  break_suggestions_enabled: true,
  slack_enabled: false,
};

export interface PolicyConfig {
  policy_version: string;
  confidence_gate: number;
  entry_persistence_s: number;
  exit_persistence_s: number;
  cooldown_s: number;
  break_expiry_s: number;
  focus_lifetime_s: number;
  stale_limit_intervals: number;
}

export interface ScenarioSourceSummary {
  task: Task;
  dataset_id: DatasetId | "mock";
  description: string;
}

export interface Scenario {
  scenario_id: string;
  name: string;
  description: string;
  data_mode: DataMode;
  duration_s: number;
  interval_s: number;
  sources: ScenarioSourceSummary[];
  available_actions: ActionType[];
  simulation: true;
}

export interface Session {
  session_id: string;
  scenario_id: string;
  scenario_name: string;
  data_mode: DataMode;
  status: SessionStatus;
  elapsed_s: number;
  duration_s: number;
  replay_speed: number;
  simulation: true;
  preferences: Preferences;
  policy: PolicyConfig;
  model_versions: Record<Task, string>;
  preprocessing_versions: Record<Task, string>;
  created_at: string;
  ended_at: string | null;
}

export interface SessionSnapshot {
  session: Session;
  latest_predictions: Partial<Record<Task, Prediction>>;
  latest_joint_state: JointState | null;
  latest_decision: Decision | null;
  active_actions: Action[];
  manual_overrides: ActionType[];
  last_seq: number;
}

// ---------- Events ----------
export type EventType =
  | "session.updated"
  | "prediction.created"
  | "joint_state.updated"
  | "decision.created"
  | "action.updated"
  | "user_response.created"
  | "preferences.updated";

interface EnvelopeBase<T extends EventType, D> {
  seq: number;
  type: T;
  session_id: string;
  scenario_time_s: number;
  emitted_at: string;
  data: D;
}

export type SessionEvent =
  | EnvelopeBase<"session.updated", Session>
  | EnvelopeBase<"prediction.created", Prediction>
  | EnvelopeBase<"joint_state.updated", JointState>
  | EnvelopeBase<"decision.created", Decision>
  | EnvelopeBase<"action.updated", Action>
  | EnvelopeBase<"user_response.created", UserResponse>
  | EnvelopeBase<"preferences.updated", Preferences>;

export type ReplayCommand = "pause" | "resume" | "end";

export interface SessionSummary {
  session_id: string;
  scenario_id: string;
  scenario_name: string;
  data_mode: DataMode;
  status: SessionStatus;
  processed_duration_s: number;
  duration_s: number;
  /** Seconds per confirmed state, computed from scenario intervals. Includes unknown. */
  state_durations_s: Record<JointStateLabel, number>;
  /** Interval before the first joint state, excluded from the distribution. */
  startup_interval_s: number;
  unknown_duration_s: number;
  actions_by_type: Partial<Record<ActionType, { total: number; succeeded: number; failed: number; uncertain: number; cancelled: number; expired: number }>>;
  suggestion_responses: Partial<Record<UserResponseKind, number>>;
  suppressed_decisions: Partial<Record<SuppressionReason, number>>;
  timeline: TimelinePoint[];
  actions: Action[];
  model_versions: Record<Task, string>;
  policy_version: string;
}

export interface TimelinePoint {
  t: number;
  workload: WorkloadLabel | null;
  valence: ValenceLabel | null;
  workload_conf: number | null;
  valence_conf: number | null;
  state: JointStateLabel | null;
}

export type ConnectionStatus = "connecting" | "connected" | "reconnecting" | "disconnected";

export interface ApiError {
  code:
    | "session_not_found"
    | "scenario_not_found"
    | "invalid_command_for_status"
    | "action_not_respondable"
    | "validation_error"
    | "dependency_unavailable"
    | "network_error";
  message: string;
  details?: unknown;
}

export class ProviderError extends Error {
  constructor(public error: ApiError) {
    super(error.message);
  }
}
