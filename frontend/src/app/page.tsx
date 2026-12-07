"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import type { DataMode, Preferences, Scenario } from "@/lib/contract/types";
import { DEFAULT_PREFERENCES, ProviderError } from "@/lib/contract/types";
import { ACTION_TYPE_TEXT, DATA_MODE_TEXT, formatClock } from "@/lib/contract/labels";
import { providerForMode } from "@/lib/provider";
import { newId } from "@/lib/ids";
import { MOCK_POLICY } from "@/lib/mock/fixtures";
import { Badge, Button, Card, SimulatedBadge, Spinner, cx } from "@/components/ui";
import { PolicyDetails, PreferencesForm } from "@/components/session/PreferencesForm";
import { requestNotificationPermission } from "@/lib/notify";

type ListState = { status: "loading" } | { status: "error"; message: string } | { status: "ready"; items: Scenario[] };

export default function SetupPage() {
  const router = useRouter();
  const [mode, setMode] = useState<DataMode>("mock");
  const [list, setList] = useState<ListState>({ status: "loading" });
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [prefs, setPrefs] = useState<Preferences>(DEFAULT_PREFERENCES);
  const [speed, setSpeed] = useState(1);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  // One idempotency key per start intent; a retry reuses it so a lost response cannot create a second session.
  const idemKey = useRef(newId("idem"));

  const load = useCallback(async () => {
    setList({ status: "loading" });
    try {
      const items = await providerForMode(mode).listScenarios();
      setList({ status: "ready", items });
      setSelectedId((cur) => (cur && items.some((s) => s.scenario_id === cur) ? cur : null));
    } catch (e) {
      setList({ status: "error", message: e instanceof ProviderError ? e.message : "Could not load scenarios." });
    }
  }, [mode]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    idemKey.current = newId("idem");
    setStartError(null);
  }, [mode, selectedId, prefs, speed]);

  const selected = list.status === "ready" ? list.items.find((s) => s.scenario_id === selectedId) ?? null : null;

  async function start() {
    if (!selected) return;
    setStarting(true);
    setStartError(null);
    requestNotificationPermission();
    try {
      const session = await providerForMode(mode).createSession(
        { scenario_id: selected.scenario_id, data_mode: mode, preferences: prefs, replay_speed: speed },
        idemKey.current,
      );
      router.push(`/sessions/${session.session_id}`);
    } catch (e) {
      setStartError(e instanceof ProviderError ? e.message : "The session could not be started.");
      setStarting(false);
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_340px]">
      <div className="space-y-6">
        <section aria-labelledby="intro" className="rounded-xl border border-border bg-surface p-5">
          <h1 id="intro" className="text-xl font-semibold tracking-tight">Start a replay session</h1>
          <p className="mt-2 max-w-3xl text-sm text-muted">
            This dashboard replays <strong className="text-text">prerecorded EEG</strong>. You are watching dataset predictions, not having your own brain
            activity measured. Workload estimates come from the Hinss2021 dataset and emotion (valence) estimates from GAMEEMO — different people and
            recordings — so every combined state is a <strong className="text-text">simulated joint state</strong>, not a measurement of one person.
          </p>
          <div className="mt-3 flex flex-wrap gap-2">
            <SimulatedBadge />
            <Badge>No live EEG</Badge>
            <Badge>No accuracy claims</Badge>
          </div>
        </section>

        <fieldset className="rounded-xl border border-border bg-surface p-5">
          <legend className="sr-only">Data mode</legend>
          <h2 className="text-sm font-semibold text-muted">Data mode</h2>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            {(
              [
                ["mock", "Prepared prediction and action events. Runs locally with simulated actions; never calls an external integration."],
                ["eeg_replay", "Predictions generated from prerecorded Hinss and GAMEEMO recordings by the FastAPI backend."],
              ] as [DataMode, string][]
            ).map(([m, desc]) => (
              <label
                key={m}
                className={cx(
                  "flex cursor-pointer gap-3 rounded-lg border p-3 transition-colors",
                  mode === m ? "border-accent bg-surface-2" : "border-border hover:bg-surface-2",
                )}
              >
                <input type="radio" name="mode" className="mt-1 accent-[var(--accent)]" checked={mode === m} onChange={() => setMode(m)} />
                <span>
                  <span className="block text-sm font-medium">{DATA_MODE_TEXT[m]}</span>
                  <span className="block text-xs text-muted">{desc}</span>
                </span>
              </label>
            ))}
          </div>
        </fieldset>

        <section aria-labelledby="scenarios-h">
          <div className="mb-3 flex items-center justify-between">
            <h2 id="scenarios-h" className="text-sm font-semibold text-muted">Scenarios · {DATA_MODE_TEXT[mode]}</h2>
            {list.status !== "loading" && (
              <Button variant="ghost" onClick={() => void load()}>
                Refresh
              </Button>
            )}
          </div>
          {list.status === "loading" && (
            <div className="grid gap-3 sm:grid-cols-2" aria-busy="true">
              {[0, 1].map((i) => (
                <div key={i} className="h-32 animate-pulse rounded-xl border border-border bg-surface" />
              ))}
            </div>
          )}
          {list.status === "error" && (
            <div className="rounded-xl border border-border bg-surface p-5 text-sm">
              <p className="font-medium">No replay scenarios are available.</p>
              <p className="mt-1 text-muted">{list.message}</p>
              {mode === "eeg_replay" && (
                <Button className="mt-3" onClick={() => setMode("mock")}>
                  Use the Mock demo instead
                </Button>
              )}
            </div>
          )}
          {list.status === "ready" && list.items.length === 0 && (
            <div className="rounded-xl border border-border bg-surface p-5 text-sm">No replay scenarios are available.</div>
          )}
          {list.status === "ready" && list.items.length > 0 && (
            <div role="radiogroup" aria-label="Scenario" className="grid gap-3 sm:grid-cols-2">
              {list.items.map((s) => {
                const active = s.scenario_id === selectedId;
                return (
                  <button
                    key={s.scenario_id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => setSelectedId(s.scenario_id)}
                    className={cx(
                      "rounded-xl border bg-surface p-4 text-left transition-colors",
                      active ? "border-accent ring-2 ring-accent/30" : "border-border hover:bg-surface-2",
                    )}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-medium">{s.name}</span>
                      <span className="shrink-0 text-xs tabular-nums text-muted">{formatClock(s.duration_s)}</span>
                    </div>
                    <p className="mt-1 line-clamp-3 text-sm text-muted">{s.description}</p>
                  </button>
                );
              })}
            </div>
          )}
        </section>
      </div>

      <aside className="space-y-4 lg:sticky lg:top-4 lg:self-start">
        <Card title="Scenario details">
          {!selected ? (
            <p className="text-sm text-muted">Choose a scenario to begin.</p>
          ) : (
            <div className="space-y-3 text-sm">
              <div>
                <div className="font-medium">{selected.name}</div>
                <div className="text-xs text-muted">
                  {formatClock(selected.duration_s)} · {selected.interval_s} s intervals · {DATA_MODE_TEXT[selected.data_mode]}
                </div>
              </div>
              <ul className="space-y-1">
                {selected.sources.map((src) => (
                  <li key={src.task} className="text-xs">
                    <span className="font-medium capitalize">{src.task}:</span> <span className="text-muted">{src.description}</span>
                  </li>
                ))}
              </ul>
              <div className="flex flex-wrap gap-1">
                {selected.available_actions.map((a) => (
                  <Badge key={a}>{ACTION_TYPE_TEXT[a]}</Badge>
                ))}
              </div>
            </div>
          )}
        </Card>

        <Card title="Preferences">
          <PreferencesForm value={prefs} onChange={(p) => setPrefs((cur) => ({ ...cur, ...p }))} />
          <div className="mt-4 border-t border-border pt-4">
              <label htmlFor="speed" className="text-sm font-medium">
                Replay speed
              </label>
              <select id="speed" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-border bg-surface px-2 py-1.5 text-sm">
                <option value={1}>1× (real time)</option>
                <option value={2}>2×</option>
                <option value={4}>4×</option>
              </select>
              <p className="mt-1 text-xs text-muted">Action lifetimes and cooldowns scale with speed. Use 1× for a real-time demo.</p>
          </div>
          <details className="mt-4 border-t border-border pt-3">
            <summary className="cursor-pointer text-sm text-muted">Policy values</summary>
            <div className="mt-3">
              {mode === "mock" ? (
                <PolicyDetails policy={{ ...MOCK_POLICY, focus_lifetime_s: 60 }} />
              ) : (
                <p className="text-sm text-muted">The backend provides the configured policy when the session starts.</p>
              )}
            </div>
          </details>
        </Card>

        <div>
          <Button variant="primary" className="w-full py-2.5" disabled={!selected || starting} onClick={() => void start()}>
            {starting ? (
              <>
                <Spinner /> Preparing session…
              </>
            ) : (
              "Start replay"
            )}
          </Button>
          {startError && (
            <div role="alert" className="mt-2 rounded-lg border border-bad/40 p-3 text-sm text-bad">
              {startError}
              <Button className="mt-2 w-full" onClick={() => void start()}>
                Retry
              </Button>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
