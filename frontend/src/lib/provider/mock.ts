import type { Preferences, ReplayCommand, Session, UserResponseKind } from "@/lib/contract/types";
import { ProviderError } from "@/lib/contract/types";
import { MOCK_FIXTURES, MOCK_POLICY, findFixture } from "@/lib/mock/fixtures";
import { MockSessionEngine } from "@/lib/mock/engine";
import { newId } from "@/lib/ids";
import type { CreateSessionRequest, DataProvider, SubscriptionHandlers } from "./types";

const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));
const KNOWN_MOCK_IDS = "neuroassist.mockSessionIds";

/**
 * Mock demo provider. Runs entirely in the browser with simulated actions and never
 * calls an external integration. State lives in memory and resets on a full reload.
 */
class MockProvider implements DataProvider {
  readonly mode = "mock" as const;
  private engines = new Map<string, MockSessionEngine>();
  private idempotency = new Map<string, string>();
  private actionIndex = new Map<string, string>(); // action_id -> session_id (filled lazily)

  async listScenarios() {
    await delay(150);
    return MOCK_FIXTURES.map((f) => structuredClone(f.scenario));
  }

  async createSession(req: CreateSessionRequest, key: string): Promise<Session> {
    await delay(600);
    const existing = this.idempotency.get(key);
    if (existing) return { ...this.engine(existing).session };
    const fixture = findFixture(req.scenario_id);
    if (!fixture) throw new ProviderError({ code: "scenario_not_found", message: "That scenario is not available." });
    const session: Session = {
      session_id: newId("ses"),
      scenario_id: fixture.scenario.scenario_id,
      scenario_name: fixture.scenario.name,
      data_mode: "mock",
      status: "created",
      elapsed_s: 0,
      duration_s: fixture.scenario.duration_s,
      replay_speed: req.replay_speed ?? 1,
      simulation: true,
      preferences: { ...req.preferences, slack_enabled: false },
      policy: { ...MOCK_POLICY, focus_lifetime_s: 60 },
      model_versions: { workload: "mock-0", emotion: "mock-0" },
      preprocessing_versions: { workload: "mock-0", emotion: "mock-0" },
      created_at: new Date().toISOString(),
      ended_at: null,
    };
    const engine = new MockSessionEngine(session, fixture);
    this.engines.set(session.session_id, engine);
    this.idempotency.set(key, session.session_id);
    rememberMockId(session.session_id);
    engine.start();
    return { ...session };
  }

  hasSession(id: string) {
    return this.engines.has(id);
  }

  private engine(id: string) {
    const e = this.engines.get(id);
    if (!e) throw new ProviderError({ code: "session_not_found", message: "Session not found." });
    return e;
  }

  async getSnapshot(id: string) {
    await delay(120);
    return this.engine(id).snapshot();
  }

  async getEvents(id: string, afterSeq: number) {
    await delay(120);
    return this.engine(id).eventsAfter(afterSeq);
  }

  subscribe(id: string, _lastSeq: number, handlers: SubscriptionHandlers) {
    const engine = this.engines.get(id);
    if (!engine) {
      handlers.onConnection("disconnected");
      return () => {};
    }
    return engine.subscribe({
      onEvent: (e) => {
        if (e.type === "action.updated") this.actionIndex.set(e.data.action_id, id);
        handlers.onEvent(e);
      },
      onConnection: handlers.onConnection,
    });
  }

  async sendCommand(id: string, command: ReplayCommand, commandId: string) {
    await delay(100);
    this.engine(id).command(command);
    return { command_id: commandId, status: "pending" as const };
  }

  async updatePreferences(id: string, partial: Partial<Preferences>) {
    await delay(300);
    return this.engine(id).updatePreferences(partial);
  }

  async respond(actionId: string, response: UserResponseKind) {
    await delay(200);
    const sid = this.actionIndex.get(actionId);
    if (!sid) throw new ProviderError({ code: "action_not_respondable", message: "This action can no longer be answered." });
    return this.engine(sid).respond(actionId, response);
  }

  async getSummary(id: string) {
    await delay(200);
    return this.engine(id).summary();
  }
}

function rememberMockId(id: string) {
  try {
    const ids: string[] = JSON.parse(sessionStorage.getItem(KNOWN_MOCK_IDS) ?? "[]");
    sessionStorage.setItem(KNOWN_MOCK_IDS, JSON.stringify([...ids, id].slice(-20)));
  } catch {
    /* storage unavailable: only affects the reload hint */
  }
}

export function wasMockSession(id: string): boolean {
  try {
    return (JSON.parse(sessionStorage.getItem(KNOWN_MOCK_IDS) ?? "[]") as string[]).includes(id);
  } catch {
    return false;
  }
}

export const mockProvider = new MockProvider();
