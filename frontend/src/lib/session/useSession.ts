"use client";

import { useCallback, useEffect, useReducer, useRef } from "react";
import type {
  Action,
  ConnectionStatus,
  Decision,
  JointState,
  Prediction,
  Preferences,
  ReplayCommand,
  Session,
  SessionEvent,
  SessionSnapshot,
  Task,
  TimelinePoint,
  UserResponse,
  UserResponseKind,
} from "@/lib/contract/types";
import { ProviderError } from "@/lib/contract/types";
import { providerForSession, type DataProvider } from "@/lib/provider";
import { newId } from "@/lib/ids";

export type FeedKind = "state" | "action" | "response" | "decision" | "connection" | "session" | "preferences";
export interface FeedEntry {
  id: string;
  seq: number | null;
  kind: FeedKind;
  scenario_time_s: number | null;
  at: string;
  title: string;
  reason: string | null;
  outcome: string | null;
  tone: "neutral" | "good" | "warn" | "bad";
  action_id?: string;
}

export interface SessionState {
  load: "loading" | "ready" | "not_found" | "error";
  loadError: string | null;
  session: Session | null;
  sessionSeq: number;
  predictions: Partial<Record<Task, Prediction>>;
  jointState: JointState | null;
  decision: Decision | null;
  decisionSeq: number;
  actions: Record<string, { action: Action; seq: number }>;
  responses: UserResponse[];
  manualOverrides: string[];
  timeline: Record<number, TimelinePoint>;
  feed: FeedEntry[];
  seen: Set<number>;
  maxSeq: number;
  connection: ConnectionStatus;
  lastUpdateAt: string | null;
}

type Msg =
  | { type: "loaded"; snapshot: SessionSnapshot; history: SessionEvent[] }
  | { type: "load_failed"; notFound: boolean; message: string }
  | { type: "events"; events: SessionEvent[] }
  | { type: "snapshot"; snapshot: SessionSnapshot }
  | { type: "connection"; status: ConnectionStatus };

const initial: SessionState = {
  load: "loading",
  loadError: null,
  session: null,
  sessionSeq: -1,
  predictions: {},
  jointState: null,
  decision: null,
  decisionSeq: -1,
  actions: {},
  responses: [],
  manualOverrides: [],
  timeline: {},
  feed: [],
  seen: new Set(),
  maxSeq: 0,
  connection: "connecting",
  lastUpdateAt: null,
};

const JS_TEXT: Record<string, string> = {
  productive_focus: "Possible productive focus",
  overload: "Possible overload or frustration",
  ordinary_work: "Ordinary working state",
  negative_unclear: "Negative affect with unclear cause",
  unknown: "Unknown",
};
const ACTION_TEXT: Record<string, string> = { focus_mode: "In-app focus mode", break_suggestion: "Break suggestion", slack_status: "Slack status" };

function applySnapshot(s: SessionState, snap: SessionSnapshot): SessionState {
  const seq = snap.last_seq;
  const next: SessionState = { ...s, manualOverrides: snap.manual_overrides };
  if (seq >= s.sessionSeq) {
    next.session = snap.session;
    next.sessionSeq = seq;
  }
  const preds = { ...s.predictions };
  for (const t of ["workload", "emotion"] as Task[]) {
    const p = snap.latest_predictions[t];
    if (p && (!preds[t] || p.seq >= preds[t]!.seq)) preds[t] = p;
  }
  next.predictions = preds;
  if (snap.latest_joint_state && (!s.jointState || snap.latest_joint_state.seq >= s.jointState.seq)) next.jointState = snap.latest_joint_state;
  if (snap.latest_decision && seq >= s.decisionSeq) {
    next.decision = snap.latest_decision;
    next.decisionSeq = seq;
  }
  const actions = { ...s.actions };
  for (const a of snap.active_actions) {
    if (!actions[a.action_id] || actions[a.action_id].seq <= seq) actions[a.action_id] = { action: a, seq };
  }
  next.actions = actions;
  return next;
}

function feedFor(s: SessionState, e: SessionEvent): FeedEntry | null {
  const base = { id: `e${e.seq}`, seq: e.seq, scenario_time_s: e.scenario_time_s, at: e.emitted_at };
  switch (e.type) {
    case "session.updated": {
      if (s.session && s.session.status === e.data.status) return null;
      const text: Record<string, string> = { running: s.session?.status === "paused" ? "Replay resumed" : "Replay started", paused: "Replay paused", completed: "Recording finished", stopped: "Session ended early", failed: "Session failed" };
      if (!text[e.data.status]) return null;
      return { ...base, kind: "session", title: text[e.data.status], reason: null, outcome: null, tone: e.data.status === "failed" ? "bad" : "neutral" };
    }
    case "joint_state.updated": {
      if (s.jointState && s.jointState.confirmed_state === e.data.confirmed_state) return null;
      if (!s.jointState && e.data.confirmed_state === "unknown") return null;
      return { ...base, kind: "state", title: `State: ${JS_TEXT[e.data.confirmed_state]}`, reason: e.data.unknown_reason, outcome: "Simulated joint state", tone: e.data.confirmed_state === "unknown" ? "warn" : "neutral" };
    }
    case "decision.created":
      if (e.data.outcome !== "suppressed") return null;
      return { ...base, kind: "decision", title: "Decision suppressed", reason: e.data.reason_text, outcome: "No action taken", tone: "warn" };
    case "action.updated": {
      const prev = s.actions[e.data.action_id]?.action;
      const a = e.data;
      const name = ACTION_TEXT[a.action_type];
      if (prev && prev.status === a.status && JSON.stringify(prev.desired_state) === JSON.stringify(a.desired_state)) return null;
      if (prev && prev.status === a.status) {
        // desired_state changed: closed by a response or the session ending
        const on = Object.values(a.desired_state).some(Boolean);
        return { ...base, kind: "action", action_id: a.action_id, title: `${name} ${on ? "shown" : "closed"}`, reason: null, outcome: null, tone: "neutral" };
      }
      const outcomeText: Record<string, [string, FeedEntry["tone"]]> = {
        pending: ["Requested", "neutral"],
        running: ["In progress", "neutral"],
        succeeded: [a.action_type === "focus_mode" ? "Focus mode is on" : "Suggestion shown", "good"],
        failed: ["Could not be completed", "bad"],
        uncertain: ["Outcome not yet confirmed", "warn"],
        expired: ["Expired", "neutral"],
        cancelled: ["Cancelled", "neutral"],
      };
      if (a.status === "running") return null; // keep the feed readable
      const [outcome, tone] = outcomeText[a.status];
      return { ...base, kind: "action", action_id: a.action_id, title: name, reason: a.status === "pending" ? a.reason_text : a.error_category, outcome, tone };
    }
    case "user_response.created": {
      const text: Record<string, string> = { pause_for_break: "Paused for break", dismiss: "Dismissed break suggestion", turn_off_focus: "Turned off focus mode (manual override)", unhelpful: "Marked unhelpful" };
      return { ...base, kind: "response", action_id: e.data.action_id, title: text[e.data.response], reason: null, outcome: "Recorded", tone: "neutral" };
    }
    case "preferences.updated": {
      const p = s.session?.preferences;
      if (!p) return null;
      const changes: string[] = [];
      if (p.automatic_actions_enabled !== e.data.automatic_actions_enabled) changes.push(`Automatic actions ${e.data.automatic_actions_enabled ? "on" : "off"}`);
      if (p.focus_mode_enabled !== e.data.focus_mode_enabled) changes.push(`Focus mode ${e.data.focus_mode_enabled ? "enabled" : "disabled"}`);
      if (p.break_suggestions_enabled !== e.data.break_suggestions_enabled) changes.push(`Break suggestions ${e.data.break_suggestions_enabled ? "enabled" : "disabled"}`);
      if (!changes.length) return null;
      return { ...base, kind: "preferences", title: changes.join(", "), reason: null, outcome: "Confirmed", tone: "neutral" };
    }
    default:
      return null;
  }
}

function applyEvent(s: SessionState, e: SessionEvent): SessionState {
  if (s.seen.has(e.seq)) return s;
  const seen = new Set(s.seen);
  seen.add(e.seq);
  const entry = feedFor(s, e);
  let next: SessionState = { ...s, seen, maxSeq: Math.max(s.maxSeq, e.seq), lastUpdateAt: e.emitted_at, feed: entry ? [...s.feed, entry] : s.feed };

  switch (e.type) {
    case "session.updated":
      if (e.seq > s.sessionSeq) next = { ...next, session: e.data, sessionSeq: e.seq };
      break;
    case "preferences.updated":
      if (next.session) next = { ...next, session: { ...next.session, preferences: e.data } };
      break;
    case "prediction.created": {
      const p = e.data;
      const cur = s.predictions[p.task];
      if (!cur || p.seq > cur.seq) next = { ...next, predictions: { ...s.predictions, [p.task]: p } };
      const pt = s.timeline[p.interval_index] ?? { t: p.scenario_start_s, workload: null, valence: null, workload_conf: null, valence_conf: null, state: null };
      const upd = p.task === "workload" ? { workload: p.label as TimelinePoint["workload"], workload_conf: p.confidence } : { valence: p.label as TimelinePoint["valence"], valence_conf: p.confidence };
      next = { ...next, timeline: { ...next.timeline, [p.interval_index]: { ...pt, ...upd } } };
      break;
    }
    case "joint_state.updated": {
      const j = e.data;
      if (!s.jointState || j.seq > s.jointState.seq) next = { ...next, jointState: j };
      const pt = next.timeline[j.interval_index] ?? { t: j.scenario_time_s - 2, workload: null, valence: null, workload_conf: null, valence_conf: null, state: null };
      next = { ...next, timeline: { ...next.timeline, [j.interval_index]: { ...pt, state: j.confirmed_state } } };
      break;
    }
    case "decision.created":
      if (e.seq > s.decisionSeq) next = { ...next, decision: e.data, decisionSeq: e.seq };
      break;
    case "action.updated": {
      const cur = s.actions[e.data.action_id];
      if (!cur || e.seq > cur.seq) next = { ...next, actions: { ...s.actions, [e.data.action_id]: { action: e.data, seq: e.seq } } };
      break;
    }
    case "user_response.created":
      next = { ...next, responses: [...s.responses, e.data] };
      break;
  }
  return next;
}

function reducer(s: SessionState, m: Msg): SessionState {
  switch (m.type) {
    case "loaded": {
      let next: SessionState = { ...s, load: "ready" };
      for (const e of [...m.history].sort((a, b) => a.seq - b.seq)) next = applyEvent(next, e);
      return applySnapshot(next, m.snapshot);
    }
    case "load_failed":
      return { ...s, load: m.notFound ? "not_found" : "error", loadError: m.message };
    case "events": {
      let next = s;
      for (const e of [...m.events].sort((a, b) => a.seq - b.seq)) next = applyEvent(next, e);
      return next;
    }
    case "snapshot":
      return applySnapshot(s, m.snapshot);
    case "connection": {
      if (m.status === s.connection) return s;
      const text: Partial<Record<ConnectionStatus, [string, FeedEntry["tone"]]>> = {
        disconnected: ["Connection lost", "bad"],
        reconnecting: ["Reconnecting…", "warn"],
        connected: ["Connection restored", "good"],
      };
      const t = text[m.status];
      const showable = t && !(m.status === "connected" && s.connection === "connecting");
      const entry: FeedEntry | null = showable
        ? { id: newId("conn"), seq: null, kind: "connection", scenario_time_s: s.session?.elapsed_s ?? null, at: new Date().toISOString(), title: t[0], reason: null, outcome: null, tone: t[1] }
        : null;
      return { ...s, connection: m.status, feed: entry ? [...s.feed, entry] : s.feed };
    }
  }
}

async function fetchAllEvents(provider: DataProvider, id: string, after: number) {
  const all: SessionEvent[] = [];
  let cursor = after;
  for (let i = 0; i < 50; i++) {
    const page = await provider.getEvents(id, cursor);
    all.push(...page.items);
    if (page.items.length < 500) break;
    cursor = page.next_after_seq;
  }
  return all;
}

export function useSession(sessionId: string) {
  const [state, dispatch] = useReducer(reducer, initial);
  const stateRef = useRef(state);
  stateRef.current = state;
  const provider = providerForSession(sessionId);
  const catchingUp = useRef(false);

  const catchUp = useCallback(async () => {
    if (catchingUp.current) return;
    catchingUp.current = true;
    try {
      const snap = await provider.getSnapshot(sessionId);
      const events = await fetchAllEvents(provider, sessionId, stateRef.current.maxSeq);
      dispatch({ type: "events", events });
      dispatch({ type: "snapshot", snapshot: snap });
    } catch {
      /* stays in reconnecting; next connection change retries */
    } finally {
      catchingUp.current = false;
    }
  }, [provider, sessionId]);

  useEffect(() => {
    let cancelled = false;
    let unsubscribe = () => {};
    let wasDown = false;
    (async () => {
      try {
        const snapshot = await provider.getSnapshot(sessionId);
        const history = await fetchAllEvents(provider, sessionId, 0);
        if (cancelled) return;
        dispatch({ type: "loaded", snapshot, history });
        unsubscribe = provider.subscribe(sessionId, snapshot.last_seq, {
          onEvent: (e) => {
            const s = stateRef.current;
            if (e.seq > s.maxSeq + 1 && s.maxSeq > 0) void catchUp(); // gap
            dispatch({ type: "events", events: [e] });
          },
          onConnection: (status) => {
            dispatch({ type: "connection", status });
            if (status === "connected" && wasDown) void catchUp();
            wasDown = status !== "connected";
          },
        });
      } catch (err) {
        if (cancelled) return;
        const pe = err instanceof ProviderError ? err.error : null;
        dispatch({ type: "load_failed", notFound: pe?.code === "session_not_found", message: pe?.message ?? "Could not load the session." });
      }
    })();
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [provider, sessionId, catchUp]);

  const command = useCallback(
    (cmd: ReplayCommand) => provider.sendCommand(sessionId, cmd, newId("cmd")),
    [provider, sessionId],
  );
  const setPreferences = useCallback(
    async (partial: Partial<Preferences>) => {
      const confirmed = await provider.updatePreferences(sessionId, partial);
      return confirmed;
    },
    [provider, sessionId],
  );
  const respond = useCallback(
    (actionId: string, response: UserResponseKind) => provider.respond(actionId, response, newId("rsp")),
    [provider, sessionId], // eslint-disable-line react-hooks/exhaustive-deps
  );

  return { state, command, setPreferences, respond, provider };
}

/** Selectors */
export function currentAction(s: SessionState): Action | null {
  const list = Object.values(s.actions)
    .map((x) => x.action)
    .filter((a) => {
      if (a.status === "pending" || a.status === "running" || a.status === "uncertain" || a.status === "failed") return true;
      return a.status === "succeeded" && Object.values(a.desired_state).some(Boolean);
    })
    .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
  // A visible break suggestion takes priority over an already-on focus mode.
  return list.find((a) => a.action_type === "break_suggestion" && a.status !== "failed") ?? list[0] ?? null;
}

export function focusActive(s: SessionState): Action | null {
  return (
    Object.values(s.actions)
      .map((x) => x.action)
      .find((a) => a.action_type === "focus_mode" && a.status === "succeeded" && a.desired_state.focus_mode) ?? null
  );
}

export function timelineArray(s: SessionState): TimelinePoint[] {
  return Object.entries(s.timeline)
    .sort((a, b) => Number(a[0]) - Number(b[0]))
    .map(([, v]) => v);
}
