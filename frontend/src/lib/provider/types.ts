import type {
  ConnectionStatus,
  DataMode,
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

export interface CreateSessionRequest {
  scenario_id: string;
  data_mode: DataMode;
  preferences: Preferences;
  replay_speed?: number;
}

export interface SubscriptionHandlers {
  onEvent: (event: SessionEvent) => void;
  onConnection: (status: ConnectionStatus) => void;
}

/**
 * Shared interface for the Mock demo and the FastAPI backend.
 * Screens and components only talk to this interface (dashboard-user-flow.md,
 * "Frontend Data and State Baseline").
 */
export interface DataProvider {
  readonly mode: DataMode;
  listScenarios(): Promise<Scenario[]>;
  /** POST /sessions with an Idempotency-Key; a repeated key returns the same session. */
  createSession(req: CreateSessionRequest, idempotencyKey: string): Promise<Session>;
  getSnapshot(sessionId: string): Promise<SessionSnapshot>;
  getEvents(sessionId: string, afterSeq: number): Promise<{ items: SessionEvent[]; next_after_seq: number }>;
  subscribe(sessionId: string, lastSeq: number, handlers: SubscriptionHandlers): () => void;
  sendCommand(sessionId: string, command: ReplayCommand, commandId: string): Promise<{ command_id: string; status: "pending" }>;
  updatePreferences(sessionId: string, partial: Partial<Preferences>): Promise<Preferences>;
  respond(actionId: string, response: UserResponseKind, responseId: string): Promise<UserResponse>;
  getSummary(sessionId: string): Promise<SessionSummary>;
  hasSession?(sessionId: string): boolean;
}
