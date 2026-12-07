"use client";

import type { JointState, Prediction, Session, ValenceLabel, WorkloadLabel } from "@/lib/contract/types";
import { JOINT_STATE_TEXT, VALENCE_TEXT, WORKLOAD_TEXT, confidenceLabel, formatClock } from "@/lib/contract/labels";
import { Card, Meter, SimulatedBadge, StatePill, cx } from "@/components/ui";

function freshness(p: Prediction, session: Session, connected: boolean): { text: string; stale: boolean } {
  if (!connected) return { text: `Last received · ${formatClock(p.scenario_end_s)}`, stale: true };
  if (session.status === "paused") return { text: `Paused · window at ${formatClock(p.scenario_start_s)}`, stale: false };
  const limit = session.policy.stale_limit_intervals * 2 + 1;
  if (session.status === "running" && session.elapsed_s - p.scenario_end_s > limit) return { text: `Stale · last window ${formatClock(p.scenario_end_s)}`, stale: true };
  return { text: `Current · window ${formatClock(p.scenario_start_s)}–${formatClock(p.scenario_end_s)}`, stale: false };
}

function Waiting({ text }: { text: string }) {
  return (
    <div className="unknown-hatch flex h-24 items-center justify-center rounded-lg text-sm text-muted" role="status">
      {text}
    </div>
  );
}

function WorkloadBars({ level }: { level: WorkloadLabel }) {
  const n = { low: 1, medium: 2, not_high: 1, high: 3, unknown: 0 }[level];
  return (
    <span aria-hidden className="inline-flex h-6 w-7 items-end justify-center gap-0.5">
      {[1, 2, 3].map((i) => (
        <span key={i} className="w-1.5 rounded-sm" style={{ height: `${i * 33}%`, background: i <= n ? "var(--accent)" : "var(--border)" }} />
      ))}
    </span>
  );
}
const VALENCE_ICON: Record<ValenceLabel, string> = { positive: "＋", negative: "－", unknown: "?" };

export function PredictionCard({ task, prediction, session, connected }: { task: "workload" | "emotion"; prediction: Prediction | undefined; session: Session; connected: boolean }) {
  const title = task === "workload" ? "Workload estimate" : "Emotion estimate";
  const source = task === "workload" ? "Recorded workload · Hinss2021" : "Recorded valence · GAMEEMO";
  if (!prediction) {
    return (
      <Card title={title} labelledBy={`${task}-h`}>
        <Waiting text="Waiting for EEG predictions." />
        <p className="mt-2 text-xs text-muted">{source}</p>
      </Card>
    );
  }
  const label = prediction.label;
  const unknown = label === "unknown";
  const text = task === "workload" ? WORKLOAD_TEXT[label as WorkloadLabel] : VALENCE_TEXT[label as ValenceLabel];
  const icon = task === "workload" ? <WorkloadBars level={label as WorkloadLabel} /> : VALENCE_ICON[label as ValenceLabel];
  const f = freshness(prediction, session, connected);
  return (
    <Card title={title} labelledBy={`${task}-h`} aside={<span className={cx("text-xs", f.stale ? "text-warn" : "text-muted")}>{f.text}</span>}>
      <div className={cx("rounded-lg p-3", unknown && "unknown-hatch", f.stale && "opacity-60")}>
        <div className="flex items-center gap-2 text-2xl font-semibold tracking-tight">
          <span aria-hidden className="w-7 text-center text-muted">
            {icon}
          </span>
          {text}
          {f.stale && <span className="text-xs font-normal text-warn">(not current)</span>}
        </div>
        {unknown && (
          <p className="mt-1 text-sm text-muted">
            {prediction.quality === "valid" ? "Not enough confidence to report a label." : "Waiting for valid EEG data."}
            {prediction.quality_reason && <span className="block text-xs">{prediction.quality_reason}</span>}
          </p>
        )}
      </div>
      <div className="mt-3 space-y-2">
        {prediction.confidence !== null ? (
          <Meter value={prediction.confidence} label={confidenceLabel(prediction.confidence_type)} />
        ) : (
          <p className="text-xs text-muted">{confidenceLabel(prediction.confidence_type)}: not available</p>
        )}
        <p className="text-xs text-muted">
          {source} · {prediction.model_version}
        </p>
      </div>
    </Card>
  );
}

export function JointStateCard({ jointState, session }: { jointState: JointState | null; session: Session }) {
  return (
    <Card title="Interpreted state" labelledBy="joint-h" aside={<SimulatedBadge />}>
      {!jointState ? (
        <Waiting text="Waiting for EEG predictions." />
      ) : (
        <div className="space-y-3">
          <div>
            <StatePill state={jointState.confirmed_state} text={JOINT_STATE_TEXT[jointState.confirmed_state]} />
            <p className="mt-2 text-xs text-muted">Confirmed state</p>
          </div>
          {jointState.candidate_state !== jointState.confirmed_state && jointState.candidate_state !== "unknown" && (
            <div className="rounded-lg border border-dashed border-border p-2">
              <div className="flex items-center justify-between text-sm">
                <span>
                  Candidate: <strong>{JOINT_STATE_TEXT[jointState.candidate_state]}</strong>
                </span>
              </div>
              {jointState.qualifying_duration_s !== null && jointState.required_duration_s !== null && (
                <div className="mt-2">
                  <div className="mb-1 flex justify-between text-xs text-muted">
                    <span>Sustained {session.status === "paused" && "(frozen while paused)"}</span>
                    <span className="tabular-nums">
                      {Math.round(jointState.qualifying_duration_s)} of {jointState.required_duration_s} s
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-surface-2">
                    <div className="h-1.5 rounded-full bg-accent" style={{ width: `${Math.min(100, (jointState.qualifying_duration_s / jointState.required_duration_s) * 100)}%` }} />
                  </div>
                </div>
              )}
            </div>
          )}
          {jointState.unknown_reason && <p className="text-sm text-muted">{jointState.unknown_reason}</p>}
          <p className="text-xs text-muted">Combines separate recordings on a constructed timeline. Not a diagnosis.</p>
        </div>
      )}
    </Card>
  );
}
