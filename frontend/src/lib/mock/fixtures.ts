import type { PolicyConfig, Quality, Scenario, ValenceLabel, WorkloadLabel } from "@/lib/contract/types";

/** One prepared prediction for one task in one scenario interval. */
export interface PredictionSpec {
  label: Exclude<WorkloadLabel, "unknown"> | Exclude<ValenceLabel, "unknown">;
  confidence: number;
  quality: Quality;
  quality_reason?: string;
}

/** A segment of scenario time with the same prepared inputs. */
export interface FixtureSegment {
  from_s: number;
  to_s: number;
  workload: PredictionSpec | null; // null = no window produced (missing)
  emotion: PredictionSpec | null;
}

export interface MockFixture {
  scenario: Scenario;
  segments: FixtureSegment[];
  /** Scenario time when the SSE stream drops, and how long (wall seconds) it stays down. */
  connection_drop?: { at_s: number; down_wall_s: number };
  /** Forced adapter outcomes, keyed by action type. */
  adapter_outcomes?: Partial<Record<"focus_mode" | "break_suggestion", "failed" | "uncertain">>;
}

/** Proposed v0.1 policy values (provisional; travel as data, never hard-coded in UI). */
export const MOCK_POLICY: PolicyConfig = {
  policy_version: "policy-0.1",
  confidence_gate: 0.7,
  entry_persistence_s: 30,
  exit_persistence_s: 10,
  cooldown_s: 300,
  break_expiry_s: 120,
  focus_lifetime_s: 180,
  stale_limit_intervals: 2,
};

const W = (label: "low" | "medium" | "high", confidence = 0.8): PredictionSpec => ({ label, confidence, quality: "valid" });
const E = (label: "positive" | "negative", confidence = 0.8): PredictionSpec => ({ label, confidence, quality: "valid" });

const mockSources = [
  { task: "workload" as const, dataset_id: "mock" as const, description: "Prepared workload events (shaped like Hinss2021 predictions)" },
  { task: "emotion" as const, dataset_id: "mock" as const, description: "Prepared valence events (shaped like GAMEEMO predictions)" },
];

const walkthroughSegments: FixtureSegment[] = [
  { from_s: 0, to_s: 20, workload: W("medium", 0.82), emotion: E("positive", 0.79) },
  { from_s: 20, to_s: 60, workload: W("high", 0.84), emotion: E("positive", 0.81) },
  { from_s: 60, to_s: 100, workload: W("high", 0.86), emotion: E("negative", 0.78) },
  {
    from_s: 100,
    to_s: 110,
    workload: W("high", 0.55),
    emotion: { label: "negative", confidence: 0, quality: "invalid", quality_reason: "amplitude above 150 µV on 3 of 14 channels" },
  },
  { from_s: 110, to_s: 120, workload: null, emotion: E("negative", 0.6) },
  { from_s: 120, to_s: 180, workload: W("medium", 0.8), emotion: E("positive", 0.77) },
];

export const MOCK_FIXTURES: MockFixture[] = [
  {
    scenario: {
      scenario_id: "mock-walkthrough-3min",
      name: "Three-minute walkthrough",
      description:
        "Ordinary work, then sustained high workload with positive valence (focus mode around 50 s), then high workload with negative valence (break suggestion around 90 s), a gap of unusable input, and recovery.",
      data_mode: "mock",
      duration_s: 180,
      interval_s: 2,
      sources: mockSources,
      available_actions: ["focus_mode", "break_suggestion"],
      simulation: true,
    },
    segments: walkthroughSegments,
  },
  {
    scenario: {
      scenario_id: "mock-low-confidence",
      name: "Low confidence",
      description:
        "Every prediction falls below the confidence gate. The joint state stays unknown and every decision is suppressed.",
      data_mode: "mock",
      duration_s: 90,
      interval_s: 2,
      sources: mockSources,
      available_actions: ["focus_mode", "break_suggestion"],
      simulation: true,
    },
    segments: [
      { from_s: 0, to_s: 45, workload: W("high", 0.58), emotion: E("positive", 0.52) },
      { from_s: 45, to_s: 90, workload: W("high", 0.63), emotion: E("negative", 0.61) },
    ],
  },
  {
    scenario: {
      scenario_id: "mock-connection-loss",
      name: "Connection loss and recovery",
      description:
        "The live stream drops at 40 s while the replay keeps running. The dashboard shows last-received data, then catches up on missed events when it reconnects.",
      data_mode: "mock",
      duration_s: 120,
      interval_s: 2,
      sources: mockSources,
      available_actions: ["focus_mode", "break_suggestion"],
      simulation: true,
    },
    segments: [
      { from_s: 0, to_s: 20, workload: W("medium"), emotion: E("positive") },
      { from_s: 20, to_s: 80, workload: W("high"), emotion: E("positive") },
      { from_s: 80, to_s: 120, workload: W("medium"), emotion: E("positive") },
    ],
    connection_drop: { at_s: 40, down_wall_s: 8 },
  },
  {
    scenario: {
      scenario_id: "mock-action-failure",
      name: "Action failure",
      description:
        "The focus-mode action fails, then the break suggestion's outcome is uncertain until it is reconciled.",
      data_mode: "mock",
      duration_s: 180,
      interval_s: 2,
      sources: mockSources,
      available_actions: ["focus_mode", "break_suggestion"],
      simulation: true,
    },
    segments: walkthroughSegments,
    adapter_outcomes: { focus_mode: "failed", break_suggestion: "uncertain" },
  },
];

export function findFixture(scenarioId: string): MockFixture | undefined {
  return MOCK_FIXTURES.find((f) => f.scenario.scenario_id === scenarioId);
}
