"use client";

import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Action, JointStateLabel, TimelinePoint } from "@/lib/contract/types";
import { ACTION_STATUS_TEXT, ACTION_TYPE_TEXT, JOINT_STATE_TEXT, VALENCE_TEXT, WORKLOAD_TEXT, formatClock } from "@/lib/contract/labels";
import { Button, Card, STATE_STYLE, cx } from "@/components/ui";

// The binary high-workload model (contract v0.3) reports `not_high`; it sits between low and medium.
const W_NUM = { low: 1, medium: 2, not_high: 1.5, high: 3 } as const;
const V_NUM = { negative: -1, positive: 1 } as const;
const W_TICK: Record<number, string> = { 1: "Low", 1.5: "Not high", 2: "Med", 3: "High" };
const V_TICK: Record<number, string> = { [-1]: "Neg", 1: "Pos" };

function ranges(points: TimelinePoint[], isUnknown: (p: TimelinePoint) => boolean, step: number) {
  const out: [number, number][] = [];
  let start: number | null = null;
  for (const p of points) {
    if (isUnknown(p)) {
      if (start === null) start = p.t;
    } else if (start !== null) {
      out.push([start, p.t]);
      start = null;
    }
  }
  if (start !== null && points.length) out.push([start, points[points.length - 1].t + step]);
  return out;
}

function stateSegments(points: TimelinePoint[], step: number) {
  const segs: { from: number; to: number; state: JointStateLabel }[] = [];
  for (const p of points) {
    if (!p.state) continue;
    const last = segs[segs.length - 1];
    if (last && last.state === p.state && Math.abs(last.to - p.t) < 1e-6) last.to = p.t + step;
    else segs.push({ from: p.t, to: p.t + step, state: p.state });
  }
  return segs;
}

export function StateTimeline({ points, duration, actions, elapsed, interval = 2 }: { points: TimelinePoint[]; duration: number; actions: Action[]; elapsed: number; interval?: number }) {
  const [selected, setSelected] = useState<string | null>(null);
  const [showTable, setShowTable] = useState(false);

  const data = useMemo(
    () =>
      points.map((p) => ({
        t: p.t,
        w: p.workload && p.workload !== "unknown" ? W_NUM[p.workload] : null,
        v: p.valence && p.valence !== "unknown" ? V_NUM[p.valence] : null,
      })),
    [points],
  );
  const binaryWorkload = useMemo(() => points.some((p) => p.workload === "not_high"), [points]);
  const wUnknown = useMemo(() => ranges(points, (p) => !p.workload || p.workload === "unknown", interval), [points, interval]);
  const vUnknown = useMemo(() => ranges(points, (p) => !p.valence || p.valence === "unknown", interval), [points, interval]);
  const segs = useMemo(() => stateSegments(points, interval), [points, interval]);
  const sel = actions.find((a) => a.action_id === selected) ?? null;
  const markers = actions.filter((a) => a.status !== "cancelled");

  const axis = { type: "number" as const, dataKey: "t", domain: [0, duration], tickFormatter: (v: number) => formatClock(v), tick: { fontSize: 11, fill: "var(--muted)" }, stroke: "var(--border)" };
  const markerLines = markers.map((a) => (
    <ReferenceLine key={a.action_id} x={a.scenario_time_s} stroke={a.action_type === "focus_mode" ? "var(--focus)" : "var(--overload)"} strokeDasharray="3 3" strokeWidth={a.action_id === selected ? 2 : 1} />
  ));

  return (
    <Card
      title="State timeline"
      labelledBy="timeline-h"
      aside={
        <Button variant="ghost" className="min-h-0 py-0.5 text-xs" onClick={() => setShowTable((v) => !v)} aria-expanded={showTable}>
          {showTable ? "Hide data table" : "Show data table"}
        </Button>
      }
    >
      {points.length === 0 ? (
        <div className="unknown-hatch flex h-48 items-center justify-center rounded-lg text-sm text-muted">Waiting for EEG predictions.</div>
      ) : (
        <div aria-hidden={showTable}>
          <div className="text-xs font-medium text-muted">Workload estimate</div>
          <div className="h-28">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data} syncId="tl" margin={{ top: 6, right: 8, left: -18, bottom: 0 }}>
                <CartesianGrid stroke="var(--border)" vertical={false} />
                <XAxis {...axis} hide />
                <YAxis domain={[0.5, 3.5]} ticks={binaryWorkload ? [1.5, 3] : [1, 2, 3]} tickFormatter={(v) => W_TICK[v]} tick={{ fontSize: 11, fill: "var(--muted)" }} stroke="var(--border)" />
                {wUnknown.map(([a, b]) => (
                  <ReferenceArea key={`wu${a}`} x1={a} x2={b} fill="var(--unknown)" fillOpacity={0.15} />
                ))}
                {markerLines}
                <ReferenceLine x={elapsed} stroke="var(--accent)" />
                <Tooltip content={<TipContent points={points} />} />
                <Line type="stepAfter" dataKey="w" stroke="var(--accent)" strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 text-xs font-medium text-muted">Valence estimate</div>
          <div className="h-24">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data} syncId="tl" margin={{ top: 6, right: 8, left: -18, bottom: 0 }}>
                <CartesianGrid stroke="var(--border)" vertical={false} />
                <XAxis {...axis} />
                <YAxis domain={[-1.6, 1.6]} ticks={[-1, 1]} tickFormatter={(v) => V_TICK[v]} tick={{ fontSize: 11, fill: "var(--muted)" }} stroke="var(--border)" />
                {vUnknown.map(([a, b]) => (
                  <ReferenceArea key={`vu${a}`} x1={a} x2={b} fill="var(--unknown)" fillOpacity={0.15} />
                ))}
                {markerLines}
                <ReferenceLine x={elapsed} stroke="var(--accent)" />
                <Tooltip content={<TipContent points={points} />} />
                <Line type="stepAfter" dataKey="v" stroke="var(--negative)" strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-3 text-xs font-medium text-muted">Interpreted state (simulated)</div>
          <div className="relative mt-1 h-6 overflow-hidden rounded-md bg-surface-2" style={{ marginLeft: 42, marginRight: 8 }}>
            {segs.map((s) => (
              <div
                key={s.from}
                title={`${formatClock(s.from)}–${formatClock(s.to)} ${JOINT_STATE_TEXT[s.state]}`}
                className={cx("absolute top-0 h-full", s.state === "unknown" && "unknown-hatch")}
                style={{ left: `${(s.from / duration) * 100}%`, width: `${((s.to - s.from) / duration) * 100}%`, background: s.state === "unknown" ? undefined : STATE_STYLE[s.state].fg, opacity: s.state === "unknown" ? 1 : 0.75 }}
              />
            ))}
          </div>
          <div className="relative mt-1 h-7" style={{ marginLeft: 42, marginRight: 8 }}>
            {markers.map((a) => (
              <button
                key={a.action_id}
                type="button"
                onClick={() => setSelected((cur) => (cur === a.action_id ? null : a.action_id))}
                aria-pressed={selected === a.action_id}
                aria-label={`${ACTION_TYPE_TEXT[a.action_type]} at ${formatClock(a.scenario_time_s)}, ${ACTION_STATUS_TEXT[a.status]}`}
                className={cx("absolute -translate-x-1/2 rounded-full border px-1.5 text-xs font-semibold", selected === a.action_id ? "bg-surface-2" : "bg-surface")}
                style={{ left: `${(a.scenario_time_s / duration) * 100}%`, color: a.action_type === "focus_mode" ? "var(--focus)" : "var(--overload)", borderColor: "currentColor" }}
              >
                {a.action_type === "focus_mode" ? "◎" : "☕"}
              </button>
            ))}
          </div>
          <Legend />
        </div>
      )}

      {sel && (
        <div className="mt-3 rounded-lg border border-accent/50 p-3 text-sm" role="region" aria-label="Selected action marker">
          <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-accent">History view · does not change the live cards</div>
          <div className="font-medium">
            {ACTION_TYPE_TEXT[sel.action_type]} at {formatClock(sel.scenario_time_s)} — {ACTION_STATUS_TEXT[sel.status]}
          </div>
          <p className="text-muted">{sel.reason_text}</p>
          <Button variant="ghost" className="mt-1 min-h-0 px-0 py-0 text-xs" onClick={() => setSelected(null)}>
            Close history view
          </Button>
        </div>
      )}

      {showTable && points.length > 0 && (
        <div className="mt-3 max-h-64 overflow-auto rounded-lg border border-border">
          <table className="w-full text-left text-xs">
            <caption className="sr-only">Timeline values per replay interval</caption>
            <thead className="sticky top-0 bg-surface-2">
              <tr>
                <th className="px-2 py-1">Time</th>
                <th className="px-2 py-1">Workload</th>
                <th className="px-2 py-1">Valence</th>
                <th className="px-2 py-1">Interpreted state</th>
              </tr>
            </thead>
            <tbody>
              {points.map((p) => (
                <tr key={p.t} className="border-t border-border">
                  <td className="px-2 py-1 tabular-nums">{formatClock(p.t)}</td>
                  <td className="px-2 py-1">
                    {p.workload ? WORKLOAD_TEXT[p.workload] : "—"}
                    {p.workload_conf !== null && <span className="text-muted"> ({Math.round(p.workload_conf * 100)}%)</span>}
                  </td>
                  <td className="px-2 py-1">
                    {p.valence ? VALENCE_TEXT[p.valence] : "—"}
                    {p.valence_conf !== null && <span className="text-muted"> ({Math.round(p.valence_conf * 100)}%)</span>}
                  </td>
                  <td className="px-2 py-1">{p.state ? JOINT_STATE_TEXT[p.state] : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

function TipContent({ points, active, label }: { points: TimelinePoint[]; active?: boolean; label?: number }) {
  if (!active || label === undefined) return null;
  const p = points.find((x) => x.t === label);
  if (!p) return null;
  return (
    <div className="rounded-md border border-border bg-surface px-2 py-1 text-xs shadow">
      <div className="font-medium tabular-nums">{formatClock(p.t)}</div>
      <div>Workload: {p.workload ? WORKLOAD_TEXT[p.workload] : "—"}</div>
      <div>Valence: {p.valence ? VALENCE_TEXT[p.valence] : "—"}</div>
      <div>State: {p.state ? JOINT_STATE_TEXT[p.state] : "—"}</div>
    </div>
  );
}

function Legend() {
  const items: JointStateLabel[] = ["productive_focus", "overload", "ordinary_work", "negative_unclear", "unknown"];
  return (
    <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
      {items.map((s) => (
        <li key={s} className="flex items-center gap-1.5">
          <span className={cx("inline-block h-2.5 w-4 rounded-sm", s === "unknown" && "unknown-hatch border border-border")} style={{ background: s === "unknown" ? undefined : STATE_STYLE[s].fg }} />
          {JOINT_STATE_TEXT[s]}
        </li>
      ))}
      <li className="flex items-center gap-1.5">
        <span className="inline-block h-2.5 w-4 rounded-sm" style={{ background: "var(--unknown)", opacity: 0.3 }} /> Unknown interval
      </li>
      <li>◎ focus action · ☕ break action</li>
    </ul>
  );
}
