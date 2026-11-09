"use client";

import type { JointState, Prediction, Session } from "@/lib/contract/types";
import { formatTime } from "@/lib/contract/labels";

export function SessionDetails({ session, predictions, jointState }: { session: Session; predictions: Partial<Record<"workload" | "emotion", Prediction>>; jointState: JointState | null }) {
  const rows: [string, string][] = [
    ["Session ID", session.session_id],
    ["Scenario ID", session.scenario_id],
    ["Created", formatTime(session.created_at)],
    ["Workload model", `${session.model_versions.workload} · ${session.preprocessing_versions.workload}`],
    ["Emotion model", `${session.model_versions.emotion} · ${session.preprocessing_versions.emotion}`],
    ["Policy", session.policy.policy_version],
    ["Simulation flag", String(session.simulation)],
  ];
  for (const t of ["workload", "emotion"] as const) {
    const p = predictions[t];
    if (p) rows.push([`Latest ${t} source`, `${p.source.recording_id} · ${p.source.window_id}`]);
  }
  if (jointState) rows.push(["Latest joint-state event", `${jointState.state_event_id} (interval ${jointState.interval_index})`]);

  return (
    <details className="rounded-xl border border-border bg-surface p-4">
      <summary className="cursor-pointer text-sm font-semibold text-muted">Session details</summary>
      <dl className="mt-3 grid gap-x-6 gap-y-1 text-sm sm:grid-cols-[auto_1fr]">
        {rows.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-muted">{k}</dt>
            <dd className="break-all font-mono text-xs leading-5">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-xs text-muted">Source participant IDs are dataset identifiers, never real people. The scenario ID is not a participant ID.</p>
    </details>
  );
}
