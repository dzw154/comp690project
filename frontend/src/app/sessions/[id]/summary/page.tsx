"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import type { JointStateLabel, Session, SessionSummary } from "@/lib/contract/types";
import { ProviderError } from "@/lib/contract/types";
import { ACTION_STATUS_TEXT, ACTION_TYPE_TEXT, DATA_MODE_TEXT, JOINT_STATE_TEXT, RESPONSE_TEXT, SESSION_STATUS_TEXT, SUPPRESSION_TEXT, formatClock } from "@/lib/contract/labels";
import { providerForSession } from "@/lib/provider";
import { wasMockSession } from "@/lib/provider/mock";
import { newId } from "@/lib/ids";
import { Badge, Button, Card, STATE_STYLE, SimulatedBadge, Spinner, cx } from "@/components/ui";
import { StateTimeline } from "@/components/session/StateTimeline";

const ORDER: JointStateLabel[] = ["productive_focus", "overload", "ordinary_work", "negative_unclear", "unknown"];

function fmtDur(s: number) {
  return s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${Math.round(s)} s`;
}

export default function SummaryPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [summary, setSummary] = useState<SessionSummary | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState<{ notFound: boolean; message: string } | null>(null);
  const [rerunning, setRerunning] = useState(false);
  const [rerunError, setRerunError] = useState<string | null>(null);
  const rerunKey = useRef(newId("idem"));

  useEffect(() => {
    const provider = providerForSession(id);
    let polls = 0;
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      try {
        const [s, snap] = await Promise.all([provider.getSummary(id), provider.getSnapshot(id)]);
        setSummary(s);
        setSession(snap.session);
        // Keep late action outcomes visible: refresh briefly while anything is unresolved.
        const unresolved = s.actions.some((a) => a.status === "pending" || a.status === "running" || a.status === "uncertain");
        if (unresolved && polls++ < 10) timer = setTimeout(load, 2000);
      } catch (e) {
        const pe = e instanceof ProviderError ? e.error : null;
        setError({ notFound: pe?.code === "session_not_found", message: pe?.message ?? "Could not load the summary." });
      }
    };
    void load();
    return () => clearTimeout(timer);
  }, [id]);

  async function runAgain() {
    if (!session) return;
    setRerunning(true);
    setRerunError(null);
    try {
      const provider = providerForSession(id);
      const next = await provider.createSession(
        { scenario_id: session.scenario_id, data_mode: session.data_mode, preferences: session.preferences, replay_speed: session.replay_speed },
        rerunKey.current,
      );
      router.push(`/sessions/${next.session_id}`);
    } catch (e) {
      setRerunError(e instanceof Error ? e.message : "Could not start a new session.");
      setRerunning(false);
    }
  }

  if (error) {
    return (
      <Card className="mx-auto max-w-lg text-center">
        <h1 className="text-lg font-semibold">{error.notFound ? "Session not found." : "The summary could not be loaded."}</h1>
        <p className="mt-2 text-sm text-muted">{wasMockSession(id) ? "Mock demo sessions reset on a full page reload." : error.message}</p>
        <Link href="/" className="mt-4 inline-block rounded-lg bg-accent px-4 py-2 text-sm font-medium text-accent-fg">
          Back to setup
        </Link>
      </Card>
    );
  }
  if (!summary || !session) {
    return (
      <p className="text-sm text-muted" role="status">
        Loading summary…
      </p>
    );
  }

  const live = summary.status === "running" || summary.status === "paused";
  const counted = ORDER.reduce((n, k) => n + summary.state_durations_s[k], 0);
  const actionTypes = Object.entries(summary.actions_by_type);
  const responses = Object.entries(summary.suggestion_responses);
  const suppressed = Object.entries(summary.suppressed_decisions);

  return (
    <div className="space-y-4">
      <section className="flex flex-wrap items-start justify-between gap-4 rounded-xl border border-border bg-surface p-5">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wide text-muted">Session summary</p>
          <h1 className="mt-1 text-xl font-semibold tracking-tight">{summary.scenario_name}</h1>
          <div className="mt-2 flex flex-wrap gap-2">
            <Badge tone={summary.status === "completed" ? "good" : "neutral"}>{SESSION_STATUS_TEXT[summary.status]}</Badge>
            <Badge tone="accent">{DATA_MODE_TEXT[summary.data_mode]}</Badge>
            <SimulatedBadge />
          </div>
          {live && (
            <p className="mt-2 text-sm text-warn">
              This session is still {summary.status}.{" "}
              <Link className="underline" href={`/sessions/${id}`}>
                Return to the live session
              </Link>
            </p>
          )}
        </div>
        <div className="flex flex-wrap gap-2">
          <Button variant="primary" disabled={rerunning} onClick={() => void runAgain()}>
            {rerunning && <Spinner />} Run again
          </Button>
          <Link href="/" className="inline-flex min-h-9 items-center rounded-lg border border-border bg-surface px-3 text-sm font-medium hover:bg-surface-2">
            Choose another scenario
          </Link>
        </div>
        {rerunError && (
          <p role="alert" className="w-full text-sm text-bad">
            {rerunError}
          </p>
        )}
      </section>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Processed replay" value={`${fmtDur(summary.processed_duration_s)}`} sub={`of ${fmtDur(summary.duration_s)} scenario`} />
        <Stat label="Unknown time" value={fmtDur(summary.unknown_duration_s)} sub={counted ? `${Math.round((summary.unknown_duration_s / counted) * 100)}% of interpreted time` : undefined} />
        <Stat label="Actions emitted" value={String(summary.actions.length)} sub={`${summary.actions.filter((a) => a.status === "failed").length} failed`} />
        <Stat label="Suggestion responses" value={String(responses.reduce((n, [, c]) => n + (c ?? 0), 0))} sub={responses.map(([k, c]) => `${c} ${RESPONSE_TEXT[k as keyof typeof RESPONSE_TEXT].toLowerCase()}`).join(", ") || "none"} />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Time by interpreted state">
          <div className="flex h-5 overflow-hidden rounded-md bg-surface-2" aria-hidden>
            {ORDER.map((k) =>
              summary.state_durations_s[k] > 0 ? (
                <div
                  key={k}
                  className={cx(k === "unknown" && "unknown-hatch")}
                  style={{ width: `${(summary.state_durations_s[k] / Math.max(counted, 1)) * 100}%`, background: k === "unknown" ? undefined : STATE_STYLE[k].fg, opacity: 0.8 }}
                />
              ) : null,
            )}
          </div>
          <table className="mt-3 w-full text-sm">
            <caption className="sr-only">Duration per interpreted state</caption>
            <tbody>
              {ORDER.map((k) => (
                <tr key={k} className="border-t border-border">
                  <td className="py-1.5">
                    <span aria-hidden style={{ color: STATE_STYLE[k].fg }}>
                      {STATE_STYLE[k].icon}{" "}
                    </span>
                    {JOINT_STATE_TEXT[k]}
                  </td>
                  <td className="py-1.5 text-right tabular-nums">{fmtDur(summary.state_durations_s[k])}</td>
                  <td className="w-16 py-1.5 text-right tabular-nums text-muted">{counted ? Math.round((summary.state_durations_s[k] / counted) * 100) : 0}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-muted">
            Computed from scenario intervals, not overlapping windows.
            {summary.startup_interval_s > 0 && ` The startup interval before the first confirmed state (${fmtDur(summary.startup_interval_s)}) is excluded.`}
          </p>
        </Card>

        <Card title="Actions and outcomes">
          {actionTypes.length === 0 ? (
            <p className="text-sm text-muted">No actions were emitted.</p>
          ) : (
            <table className="w-full text-sm">
              <thead className="text-xs text-muted">
                <tr>
                  <th className="py-1 text-left font-medium">Action</th>
                  <th className="py-1 text-right font-medium">Total</th>
                  <th className="py-1 text-right font-medium">Succeeded</th>
                  <th className="py-1 text-right font-medium">Failed</th>
                  <th className="py-1 text-right font-medium">Other</th>
                </tr>
              </thead>
              <tbody>
                {actionTypes.map(([k, v]) => (
                  <tr key={k} className="border-t border-border">
                    <td className="py-1.5">{ACTION_TYPE_TEXT[k as keyof typeof ACTION_TYPE_TEXT]}</td>
                    <td className="py-1.5 text-right tabular-nums">{v!.total}</td>
                    <td className="py-1.5 text-right tabular-nums">{v!.succeeded}</td>
                    <td className="py-1.5 text-right tabular-nums">{v!.failed}</td>
                    <td className="py-1.5 text-right tabular-nums text-muted">{v!.uncertain + v!.cancelled}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <ul className="mt-3 space-y-1 text-sm">
            {summary.actions.map((a) => (
              <li key={a.action_id} className="flex justify-between gap-2">
                <span>
                  <span className="tabular-nums text-muted">{formatClock(a.scenario_time_s)}</span> {ACTION_TYPE_TEXT[a.action_type]}
                </span>
                <span className={cx(a.status === "failed" ? "text-bad" : a.status === "uncertain" ? "text-warn" : "text-muted")}>{ACTION_STATUS_TEXT[a.status]}</span>
              </li>
            ))}
          </ul>
          {suppressed.length > 0 && (
            <div className="mt-4 border-t border-border pt-3">
              <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">Suppressed decisions</h3>
              <ul className="space-y-0.5 text-sm">
                {suppressed.map(([k, c]) => (
                  <li key={k} className="flex justify-between">
                    <span>{SUPPRESSION_TEXT[k as keyof typeof SUPPRESSION_TEXT]}</span>
                    <span className="tabular-nums">{c}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </Card>
      </div>

      <StateTimeline points={summary.timeline} duration={summary.duration_s} actions={summary.actions} elapsed={summary.processed_duration_s} />

      <Card title="Limitations">
        <ul className="list-disc space-y-1 pl-5 text-sm text-muted">
          <li>Joint states combine separate recordings (Hinss2021 workload, GAMEEMO valence) on a constructed timeline; they are simulated, not one person&apos;s state.</li>
          <li>Accepting or dismissing a suggestion does not change the recording and does not show that fatigue improved.</li>
          <li>No exhaustion or productivity score is reported. Classifier metrics are evaluated offline, separately per dataset.</li>
          {summary.data_mode === "mock" && <li>Mock demo uses prepared events; it makes no claims about classifier performance.</li>}
        </ul>
        <p className="mt-2 text-xs text-muted">
          Models: workload {summary.model_versions.workload}, emotion {summary.model_versions.emotion} · {summary.policy_version}
        </p>
      </Card>
    </div>
  );
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-xl border border-border bg-surface p-4">
      <div className="text-xs text-muted">{label}</div>
      <div className="mt-1 text-2xl font-semibold tabular-nums tracking-tight">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-muted">{sub}</div>}
    </div>
  );
}
