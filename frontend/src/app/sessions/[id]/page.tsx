"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import type { Preferences } from "@/lib/contract/types";
import { currentAction, focusActive, timelineArray, useSession } from "@/lib/session/useSession";
import { wasMockSession } from "@/lib/provider/mock";
import { SessionHeader } from "@/components/session/SessionHeader";
import { JointStateCard, PredictionCard } from "@/components/session/PredictionCards";
import { ActionPanel } from "@/components/session/ActionPanel";
import { StateTimeline } from "@/components/session/StateTimeline";
import { ActivityFeed } from "@/components/session/ActivityFeed";
import { PreferencesDrawer } from "@/components/session/PreferencesDrawer";
import { SessionDetails } from "@/components/session/SessionDetails";
import { ToastStack, useToasts } from "@/components/session/Toasts";
import { Button, Card } from "@/components/ui";
import { notifySystem } from "@/lib/notify";

export default function SessionPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { state, command, setPreferences, respond } = useSession(id);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [automationPending, setAutomationPending] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const prefsBtn = useRef<HTMLButtonElement>(null);

  const focus = focusActive(state);
  const { toasts, push, dismiss, held } = useToasts(!!focus);
  const seenFeed = useRef(0);

  // Turn feed entries into toasts and screen-reader announcements (never every prediction).
  useEffect(() => {
    const fresh = state.feed.slice(seenFeed.current);
    seenFeed.current = state.feed.length;
    if (state.load !== "ready") return;
    for (const e of fresh) {
      if (e.kind === "state") push(e.title, false);
      else if (e.kind === "connection") {
        push(e.title, true);
        setAnnouncement(e.title);
      } else if (e.kind === "action") {
        if (e.title.startsWith("Break") && e.outcome === "Suggestion shown") continue; // dedicated "Need a break?" toast below
        const essential = e.tone === "bad" || e.tone === "warn" || e.title.startsWith("Break");
        if (e.outcome === "Requested") continue;
        const text = e.outcome ? `${e.title}: ${e.outcome}` : e.title;
        push(text, essential);
        setAnnouncement(text);
      }
    }
  }, [state.feed, state.load, push]);

  // "Need a break?" notification: once per break suggestion, as an essential toast (shown even
  // in focus mode) plus a system notification when the browser allows it.
  const notifiedBreaks = useRef(new Set<string>());
  useEffect(() => {
    if (state.load !== "ready") return;
    for (const { action: a } of Object.values(state.actions)) {
      if (a.action_type !== "break_suggestion" || a.status !== "succeeded" || !a.desired_state.break_suggestion_visible) continue;
      if (notifiedBreaks.current.has(a.action_id)) continue;
      notifiedBreaks.current.add(a.action_id);
      const body = a.suggestion ?? "Consider a short break.";
      push(`☕ Need a break? ${body}`, true);
      setAnnouncement(`Need a break? ${body}`);
      notifySystem("Need a break?", body);
    }
  }, [state.actions, state.load, push]);

  // Open the summary once the server confirms the session ended.
  const status = state.session?.status;
  useEffect(() => {
    if (status === "completed" || status === "stopped") {
      const t = setTimeout(() => router.push(`/sessions/${id}/summary`), 2500);
      return () => clearTimeout(t);
    }
  }, [status, id, router]);

  if (state.load === "loading") {
    return (
      <div className="space-y-4" aria-busy="true">
        <p className="text-sm text-muted" role="status">
          Preparing replay…
        </p>
        <div className="h-28 animate-pulse rounded-xl border border-border bg-surface" />
        <div className="grid gap-4 md:grid-cols-3">
          {[0, 1, 2].map((i) => (
            <div key={i} className="h-40 animate-pulse rounded-xl border border-border bg-surface" />
          ))}
        </div>
      </div>
    );
  }

  if (state.load === "not_found" || state.load === "error" || !state.session) {
    const mockLost = wasMockSession(id);
    return (
      <Card className="mx-auto max-w-lg text-center">
        <h1 className="text-lg font-semibold">{state.load === "error" ? "The session could not be loaded." : "Session not found."}</h1>
        <p className="mt-2 text-sm text-muted">
          {mockLost
            ? "This was a Mock demo session. Mock sessions run in the browser tab and reset on a full page reload."
            : state.loadError ?? "The link may be wrong or the session may have been removed."}
        </p>
        <Link href="/" className="mt-4 inline-block rounded-lg bg-accent px-4 py-2 text-sm font-medium text-accent-fg">
          Back to setup
        </Link>
      </Card>
    );
  }

  const session = state.session;
  const connected = state.connection === "connected";
  const action = currentAction(state);
  const actions = Object.values(state.actions).map((x) => x.action);
  const ended = status === "completed" || status === "stopped";

  async function toggleAutomation(v: boolean) {
    setAutomationPending(true);
    try {
      await setPreferences({ automatic_actions_enabled: v });
    } finally {
      setAutomationPending(false);
    }
  }

  async function applyPrefs(patch: Partial<Preferences>) {
    await setPreferences(patch);
  }

  return (
    <div className="space-y-4">
      <div className="sr-only" aria-live="assertive">
        {announcement}
      </div>

      <SessionHeader
        session={session}
        connection={state.connection}
        lastUpdateAt={state.lastUpdateAt}
        onCommand={async (c) => {
          await command(c);
        }}
        onToggleAutomation={toggleAutomation}
        automationPending={automationPending}
        onOpenPreferences={() => setDrawerOpen(true)}
        preferencesButtonRef={prefsBtn}
      />

      {ended && (
        <div role="status" className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-accent/50 bg-surface p-4">
          <span className="font-medium">{status === "completed" ? "Completed — the recording finished." : "Stopped early."} Opening the summary…</span>
          <Button variant="primary" onClick={() => router.push(`/sessions/${id}/summary`)}>
            View summary
          </Button>
        </div>
      )}

      {focus && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-2 text-sm" style={{ borderColor: "var(--focus)", background: "var(--focus-bg)" }}>
          <span>
            <strong style={{ color: "var(--focus)" }}>◎ In-app focus mode is on.</strong> Nonessential notifications from this app are held
            {held > 0 ? ` (${held} held)` : ""}. Controls, warnings and break suggestions stay visible.
          </span>
          {focus.allowed_responses.includes("turn_off_focus") && (
            <Button className="min-h-0 py-1" disabled={!connected} onClick={() => void respond(focus.action_id, "turn_off_focus")}>
              Turn off focus mode
            </Button>
          )}
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-3">
        <PredictionCard task="workload" prediction={state.predictions.workload} session={session} connected={connected} />
        <PredictionCard task="emotion" prediction={state.predictions.emotion} session={session} connected={connected} />
        <JointStateCard jointState={state.jointState} session={session} />
      </div>

      <div className="grid gap-4 lg:grid-cols-[1fr_380px]">
        <div className="order-2 lg:order-1">
          <StateTimeline points={timelineArray(state)} duration={session.duration_s} actions={actions} elapsed={session.elapsed_s} />
        </div>
        <div className="order-1 lg:order-2">
          <ActionPanel
            action={action}
            decision={state.decision}
            session={session}
            connected={connected}
            onRespond={async (aid, r) => {
              await respond(aid, r);
            }}
          />
        </div>
      </div>

      <ActivityFeed entries={state.feed} />
      <SessionDetails session={session} predictions={state.predictions} jointState={state.jointState} />

      <PreferencesDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        confirmed={session.preferences}
        policy={session.policy}
        connected={connected}
        onApply={applyPrefs}
        returnFocusTo={prefsBtn}
      />
      <ToastStack toasts={toasts} dismiss={dismiss} />
    </div>
  );
}
