import type {
  ActionStatus,
  ActionType,
  ConfidenceType,
  DataMode,
  DecisionOutcome,
  JointStateLabel,
  SessionStatus,
  SuppressionReason,
  UserResponseKind,
  ValenceLabel,
  WorkloadLabel,
} from "./types";

export const JOINT_STATE_TEXT: Record<JointStateLabel, string> = {
  productive_focus: "Possible productive focus",
  overload: "Possible overload or frustration",
  ordinary_work: "Ordinary working state",
  negative_unclear: "Negative affect with unclear cause",
  unknown: "Unknown",
};

export const WORKLOAD_TEXT: Record<WorkloadLabel, string> = {
  low: "Low",
  medium: "Medium",
  high: "High",
  not_high: "Not high",
  unknown: "Unknown",
};

export const VALENCE_TEXT: Record<ValenceLabel, string> = {
  positive: "Positive valence",
  negative: "Negative valence",
  unknown: "Unknown",
};

export const DATA_MODE_TEXT: Record<DataMode, string> = {
  eeg_replay: "EEG replay",
  mock: "Mock demo",
};

export const SESSION_STATUS_TEXT: Record<SessionStatus, string> = {
  created: "Preparing",
  running: "Running",
  paused: "Paused",
  completed: "Completed",
  stopped: "Stopped early",
  failed: "Failed",
};

export const ACTION_TYPE_TEXT: Record<ActionType, string> = {
  focus_mode: "In-app focus mode",
  break_suggestion: "Break suggestion",
  slack_status: "Slack status",
};

export const ACTION_STATUS_TEXT: Record<ActionStatus, string> = {
  pending: "Pending",
  running: "In progress",
  succeeded: "Succeeded",
  failed: "Failed",
  expired: "Expired",
  cancelled: "Cancelled",
  uncertain: "Outcome not yet confirmed",
};

export const DECISION_OUTCOME_TEXT: Record<DecisionOutcome, string> = {
  no_action: "No action needed",
  waiting: "Waiting",
  action_requested: "Action requested",
  suppressed: "Suppressed",
};

export const SUPPRESSION_TEXT: Record<SuppressionReason, string> = {
  replay_paused: "Replay is paused",
  automation_off: "Automatic actions are off",
  category_disabled: "This action category is disabled",
  cooldown: "Cooldown is active for this action",
  already_active: "This action is already active",
  low_confidence: "Model confidence is below the gate",
  stale_input: "Input is stale",
  invalid_input: "Input is missing or invalid",
  manual_override: "You turned this off manually",
};

export const RESPONSE_TEXT: Record<UserResponseKind, string> = {
  pause_for_break: "Paused for break",
  dismiss: "Dismissed",
  turn_off_focus: "Turned off focus mode",
  unhelpful: "Marked unhelpful",
};

export function confidenceLabel(type: ConfidenceType | null): string {
  return type === "score" ? "Model score" : "Model confidence";
}

export function formatClock(s: number): string {
  const total = Math.max(0, Math.floor(s));
  const m = Math.floor(total / 60);
  const sec = total % 60;
  return `${m}:${sec.toString().padStart(2, "0")}`;
}

export function formatTime(iso: string): string {
  return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
