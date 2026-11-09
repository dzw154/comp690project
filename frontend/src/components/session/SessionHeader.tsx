"use client";

import { useEffect, useState } from "react";
import type { ConnectionStatus, ReplayCommand, Session } from "@/lib/contract/types";
import { DATA_MODE_TEXT, SESSION_STATUS_TEXT, formatClock, formatTime } from "@/lib/contract/labels";
import { Badge, Button, SimulatedBadge, Spinner, Switch } from "@/components/ui";

const CONNECTION_TEXT: Record<ConnectionStatus, [string, "good" | "warn" | "bad" | "neutral"]> = {
  connecting: ["Connecting…", "neutral"],
  connected: ["Connected", "good"],
  reconnecting: ["Reconnecting…", "warn"],
  disconnected: ["Connection lost", "bad"],
};

export function SessionHeader({
  session,
  connection,
  lastUpdateAt,
  onCommand,
  onToggleAutomation,
  automationPending,
  onOpenPreferences,
  preferencesButtonRef,
}: {
  session: Session;
  connection: ConnectionStatus;
  lastUpdateAt: string | null;
  onCommand: (c: ReplayCommand) => Promise<void>;
  onToggleAutomation: (v: boolean) => Promise<void>;
  automationPending: boolean;
  onOpenPreferences: () => void;
  preferencesButtonRef: React.RefObject<HTMLButtonElement | null>;
}) {
  const [pending, setPending] = useState<ReplayCommand | null>(null);
  const [error, setError] = useState<string | null>(null);
  const connected = connection === "connected";
  const ended = ["completed", "stopped", "failed"].includes(session.status);

  // A command stays pending until the backend confirms the status via session.updated.
  useEffect(() => {
    if (!pending) return;
    const done =
      (pending === "pause" && session.status === "paused") ||
      (pending === "resume" && session.status === "running") ||
      (pending === "end" && (session.status === "stopped" || session.status === "completed"));
    if (done) setPending(null);
  }, [session.status, pending]);

  async function run(c: ReplayCommand) {
    setError(null);
    setPending(c);
    try {
      await onCommand(c);
    } catch (e) {
      setPending(null);
      setError(e instanceof Error ? e.message : "Command failed.");
    }
  }

  async function toggle(v: boolean) {
    setError(null);
    try {
      await onToggleAutomation(v);
    } catch (e) {
      setError(e instanceof Error ? `Automatic actions unchanged: ${e.message}` : "Could not change automatic actions.");
    }
  }

  const [connText, connTone] = CONNECTION_TEXT[connection];
  const progress = session.duration_s ? (session.elapsed_s / session.duration_s) * 100 : 0;

  return (
    <section aria-label="Session controls" className="rounded-xl border border-border bg-surface p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">{session.scenario_name}</h1>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <Badge tone="accent">{DATA_MODE_TEXT[session.data_mode]}</Badge>
            <SimulatedBadge />
            <Badge tone={session.status === "running" ? "good" : session.status === "paused" ? "warn" : "neutral"}>
              Replay: {session.status === "paused" ? `Paused at ${formatClock(session.elapsed_s)}` : SESSION_STATUS_TEXT[session.status]}
            </Badge>
            <Badge tone={connTone}>
              <span aria-hidden>{connected ? "●" : "○"}</span> {connText}
            </Badge>
            {session.replay_speed !== 1 && <Badge>{session.replay_speed}× speed</Badge>}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {session.status === "paused" ? (
            <Button variant="primary" disabled={!connected || !!pending} onClick={() => void run("resume")}>
              {pending === "resume" ? <Spinner /> : <span aria-hidden>▶</span>} Resume replay
            </Button>
          ) : (
            <Button disabled={!connected || !!pending || session.status !== "running"} onClick={() => void run("pause")}>
              {pending === "pause" ? <Spinner /> : <span aria-hidden>❚❚</span>} Pause replay
            </Button>
          )}
          <Button variant="danger" disabled={!connected || !!pending || ended} onClick={() => void run("end")}>
            {pending === "end" && <Spinner />} End session
          </Button>
          <Button ref={preferencesButtonRef} variant="ghost" onClick={onOpenPreferences} aria-haspopup="dialog">
            ⚙ Preferences
          </Button>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-x-6 gap-y-3">
        <div className="min-w-[220px] flex-1">
          <div className="mb-1 flex justify-between text-xs text-muted">
            <span>Replay position</span>
            <span className="tabular-nums">
              {formatClock(session.elapsed_s)} / {formatClock(session.duration_s)}
            </span>
          </div>
          <div className="h-2 rounded-full bg-surface-2" role="progressbar" aria-label="Replay position" aria-valuemin={0} aria-valuemax={session.duration_s} aria-valuenow={Math.round(session.elapsed_s)}>
            <div className="h-2 rounded-full bg-accent" style={{ width: `${progress}%` }} />
          </div>
        </div>
        <div className="w-full sm:w-72">
          <Switch
            label="Automatic actions"
            description={session.preferences.automatic_actions_enabled ? "On — eligible actions may run" : "Off — predictions continue, actions suppressed"}
            checked={session.preferences.automatic_actions_enabled}
            onChange={(v) => void toggle(v)}
            pending={automationPending}
            disabled={!connected || ended}
          />
        </div>
      </div>

      {!connected && lastUpdateAt && (
        <p role="status" className="mt-3 rounded-lg bg-surface-2 px-3 py-2 text-sm text-warn">
          {connection === "reconnecting" ? "Reconnecting…" : "Connection lost. Showing the last received data."} Last update {formatTime(lastUpdateAt)}. Controls that need
          acknowledgement are disabled; the replay may still be running.
        </p>
      )}
      {error && (
        <p role="alert" className="mt-3 text-sm text-bad">
          {error}
        </p>
      )}
      <p className="mt-3 text-xs text-muted">
        {session.data_mode === "mock"
          ? "Mock demo runs in this browser tab and resets on a full page reload."
          : "Closing this tab does not end the session; the replay keeps running on the server."}
      </p>
    </section>
  );
}
