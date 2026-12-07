"use client";

import { useEffect, useState } from "react";
import type { Action, Decision, Session, UserResponseKind } from "@/lib/contract/types";
import { ACTION_TYPE_TEXT, DECISION_OUTCOME_TEXT, SUPPRESSION_TEXT, formatTime } from "@/lib/contract/labels";
import { Badge, Button, Card, Spinner } from "@/components/ui";

function useNow(ms = 1000) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), ms);
    return () => clearInterval(t);
  }, [ms]);
  return now;
}

function remaining(iso: string | null, now: number) {
  if (!iso) return null;
  const s = Math.max(0, Math.round((Date.parse(iso) - now) / 1000));
  return s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`;
}

export function ActionPanel({
  action,
  decision,
  session,
  connected,
  onRespond,
}: {
  action: Action | null;
  decision: Decision | null;
  session: Session;
  connected: boolean;
  onRespond: (actionId: string, r: UserResponseKind) => Promise<void>;
}) {
  const now = useNow();
  const [pending, setPending] = useState<UserResponseKind | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setPending(null);
    setError(null);
  }, [action?.action_id, action?.allowed_responses.length]);

  async function respond(r: UserResponseKind) {
    if (!action) return;
    setPending(r);
    setError(null);
    try {
      await onRespond(action.action_id, r);
    } catch (e) {
      setPending(null);
      setError(e instanceof Error ? e.message : "Response was not recorded.");
    }
  }

  const can = (r: UserResponseKind) => !!action?.allowed_responses.includes(r);

  return (
    <Card title="Current action or decision" labelledBy="action-h" className="h-full">
      <div aria-live="polite" className="space-y-4">
        {action ? <ActionBody action={action} now={now} /> : null}

        {action && action.allowed_responses.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {can("pause_for_break") && (
              <Button variant="primary" disabled={!!pending || !connected} onClick={() => void respond("pause_for_break")}>
                {pending === "pause_for_break" && <Spinner />} Pause for break
              </Button>
            )}
            {can("dismiss") && (
              <Button disabled={!!pending || !connected} onClick={() => void respond("dismiss")}>
                {pending === "dismiss" && <Spinner />} Dismiss
              </Button>
            )}
            {can("turn_off_focus") && (
              <Button disabled={!!pending || !connected} onClick={() => void respond("turn_off_focus")}>
                {pending === "turn_off_focus" && <Spinner />} Turn off focus mode
              </Button>
            )}
          </div>
        )}
        {error && (
          <p role="alert" className="text-sm text-bad">
            {error}
          </p>
        )}

        <div className={action ? "border-t border-border pt-3" : ""}>
          <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">Why</h3>
          {decision ? (
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone={decision.outcome === "suppressed" ? "warn" : decision.outcome === "action_requested" ? "accent" : "neutral"}>
                  {DECISION_OUTCOME_TEXT[decision.outcome]}
                </Badge>
                {decision.suppression_reason && <span className="text-xs text-muted">{SUPPRESSION_TEXT[decision.suppression_reason]}</span>}
              </div>
              <p className="text-sm">{decision.reason_text}</p>
            </div>
          ) : (
            <p className="text-sm text-muted">Waiting for EEG predictions.</p>
          )}
          {session.status === "paused" && <p className="mt-2 text-sm text-warn">Replay is paused. New adaptive actions are blocked until you resume.</p>}
          {!session.preferences.automatic_actions_enabled && <p className="mt-2 text-sm text-warn">Automatic actions are off. Predictions continue; decisions are marked suppressed.</p>}
        </div>
      </div>
    </Card>
  );
}

function ActionBody({ action, now }: { action: Action; now: number }) {
  const name = ACTION_TYPE_TEXT[action.action_type];
  const left = remaining(action.expires_at, now);
  switch (action.status) {
    case "pending":
    case "running":
      return (
        <div className="rounded-lg border border-border p-3">
          <div className="flex items-center gap-2 font-medium">
            <Spinner /> {action.action_type === "focus_mode" ? "Turning on in-app focus mode…" : "Preparing a break suggestion…"}
          </div>
          <p className="mt-1 text-sm text-muted">{action.reason_text}</p>
          <p className="mt-1 text-xs text-muted">Not active until confirmed.</p>
        </div>
      );
    case "failed":
      return (
        <div className="rounded-lg border border-bad/50 p-3">
          <div className="font-medium text-bad">
            <span aria-hidden>✕ </span>The action could not be completed.
          </div>
          <p className="mt-1 text-sm">
            {name}: {action.error_category ?? "unknown error"}. No backend retry is pending.
          </p>
        </div>
      );
    case "uncertain":
      return (
        <div className="rounded-lg border border-warn/50 p-3">
          <div className="flex items-center gap-2 font-medium text-warn">
            <Spinner /> The action outcome is not yet confirmed.
          </div>
          <p className="mt-1 text-sm text-muted">
            {name} is being reconciled by the backend. No manual retry is offered so the action cannot be duplicated.
          </p>
        </div>
      );
    case "succeeded":
      if (action.action_type === "break_suggestion") {
        return (
          <div className="rounded-lg p-3" style={{ background: "var(--overload-bg)" }}>
            <div className="text-lg font-semibold" style={{ color: "var(--overload)" }}>
              <span aria-hidden>☕ </span>Need a break?
            </div>
            {action.suggestion && (
              <p className="mt-1 text-base font-medium">
                Try this: {action.suggestion}
              </p>
            )}
            <p className="mt-1 text-sm text-muted">{action.reason_text}</p>
            {left && <p className="mt-1 text-xs text-muted">This suggestion closes in {left} if you do nothing.</p>}
          </div>
        );
      }
      return (
        <div className="rounded-lg p-3" style={{ background: "var(--focus-bg)" }}>
          <div className="text-lg font-semibold" style={{ color: "var(--focus)" }}>
            <span aria-hidden>◎ </span>In-app focus mode is on
          </div>
          <p className="mt-1 text-sm">{action.reason_text}</p>
          <p className="mt-1 text-xs text-muted">
            Holds this app&apos;s nonessential notifications only — system notifications are unchanged.
            {left && ` Ends in ${left} unless renewed.`}
          </p>
        </div>
      );
    default:
      return (
        <p className="text-sm text-muted">
          {name}: {action.status} at {formatTime(action.created_at)}
        </p>
      );
  }
}
