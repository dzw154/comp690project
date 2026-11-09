import type {
  Preferences,
  ReplayCommand,
  Scenario,
  Session,
  SessionEvent,
  SessionSnapshot,
  SessionSummary,
  UserResponse,
  UserResponseKind,
} from "@/lib/contract/types";
import { ProviderError } from "@/lib/contract/types";
import type { CreateSessionRequest, DataProvider, SubscriptionHandlers } from "./types";

const BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000/api/v1";
const EVENT_TYPES: SessionEvent["type"][] = [
  "session.updated",
  "prediction.created",
  "joint_state.updated",
  "decision.created",
  "action.updated",
  "user_response.created",
  "preferences.updated",
];

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ProviderError({ code: "network_error", message: "Could not reach the replay service." });
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new ProviderError(body?.error ?? { code: "dependency_unavailable", message: `Request failed (${res.status}).` });
  }
  return res.json() as Promise<T>;
}

/** EEG replay provider: FastAPI REST snapshots/commands plus one SSE stream per session. */
class HttpProvider implements DataProvider {
  readonly mode = "eeg_replay" as const;

  async listScenarios() {
    const all = await call<Scenario[]>("/scenarios");
    return all.filter((s) => s.data_mode === "eeg_replay");
  }

  createSession(req: CreateSessionRequest, key: string) {
    return call<Session>("/sessions", { method: "POST", body: JSON.stringify(req), headers: { "Idempotency-Key": key } });
  }

  getSnapshot(id: string) {
    return call<SessionSnapshot>(`/sessions/${encodeURIComponent(id)}`);
  }

  getEvents(id: string, afterSeq: number) {
    return call<{ items: SessionEvent[]; next_after_seq: number }>(`/sessions/${encodeURIComponent(id)}/events?after_seq=${afterSeq}&limit=500`);
  }

  subscribe(id: string, _lastSeq: number, handlers: SubscriptionHandlers) {
    // EventSource sends Last-Event-ID automatically on its own reconnects.
    const es = new EventSource(`${BASE}/sessions/${encodeURIComponent(id)}/stream`);
    handlers.onConnection("connecting");
    es.onopen = () => handlers.onConnection("connected");
    es.onerror = () => handlers.onConnection(es.readyState === EventSource.CLOSED ? "disconnected" : "reconnecting");
    const listener = (msg: MessageEvent) => {
      try {
        handlers.onEvent(JSON.parse(msg.data) as SessionEvent);
      } catch {
        /* ignore malformed frame */
      }
    };
    for (const t of EVENT_TYPES) es.addEventListener(t, listener as EventListener);
    es.onmessage = listener;
    return () => es.close();
  }

  sendCommand(id: string, command: ReplayCommand, commandId: string) {
    return call<{ command_id: string; status: "pending" }>(`/sessions/${encodeURIComponent(id)}/commands`, {
      method: "POST",
      body: JSON.stringify({ command, command_id: commandId }),
    });
  }

  updatePreferences(id: string, partial: Partial<Preferences>) {
    return call<Preferences>(`/sessions/${encodeURIComponent(id)}/preferences`, { method: "PATCH", body: JSON.stringify(partial) });
  }

  respond(actionId: string, response: UserResponseKind, responseId: string) {
    return call<UserResponse>(`/actions/${encodeURIComponent(actionId)}/responses`, {
      method: "POST",
      body: JSON.stringify({ response, response_id: responseId }),
    });
  }

  getSummary(id: string) {
    return call<SessionSummary>(`/sessions/${encodeURIComponent(id)}/summary`);
  }
}

export const httpProvider = new HttpProvider();
