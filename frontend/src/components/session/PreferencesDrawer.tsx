"use client";

import { useEffect, useRef, useState } from "react";
import type { PolicyConfig, Preferences } from "@/lib/contract/types";
import { Button, Spinner } from "@/components/ui";
import { PolicyDetails, PreferencesForm } from "./PreferencesForm";

export function PreferencesDrawer({
  open,
  onClose,
  confirmed,
  policy,
  connected,
  onApply,
  returnFocusTo,
}: {
  open: boolean;
  onClose: () => void;
  confirmed: Preferences;
  policy: PolicyConfig;
  connected: boolean;
  onApply: (patch: Partial<Preferences>) => Promise<void>;
  returnFocusTo: React.RefObject<HTMLButtonElement | null>;
}) {
  const [draft, setDraft] = useState(confirmed);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const panelRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open) {
      setDraft(confirmed);
      setError(null);
      setTimeout(() => panelRef.current?.querySelector<HTMLElement>("button,[href],input")?.focus(), 0);
    }
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  function close() {
    onClose();
    setTimeout(() => returnFocusTo.current?.focus(), 0);
  }

  const patch: Partial<Preferences> = {};
  (Object.keys(draft) as (keyof Preferences)[]).forEach((k) => {
    if (draft[k] !== confirmed[k]) patch[k] = draft[k];
  });
  const dirty = Object.keys(patch).length > 0;

  async function apply() {
    setSaving(true);
    setError(null);
    try {
      await onApply(patch);
      close();
    } catch (e) {
      setError(`Preferences unchanged: ${e instanceof Error ? e.message : "request failed"}`);
    } finally {
      setSaving(false);
    }
  }

  if (!open) return null;
  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <div className="absolute inset-0 bg-black/30" onClick={close} aria-hidden />
      <div ref={panelRef} role="dialog" aria-modal="true" aria-labelledby="prefs-title" className="relative flex h-full w-full max-w-md flex-col border-l border-border bg-surface shadow-xl">
        <div className="flex items-center justify-between border-b border-border p-4">
          <h2 id="prefs-title" className="font-semibold">
            Preferences
          </h2>
          <Button variant="ghost" onClick={close} aria-label="Close preferences">
            ✕
          </Button>
        </div>
        <div className="flex-1 space-y-6 overflow-auto p-4">
          <PreferencesForm value={draft} onChange={(p) => setDraft((d) => ({ ...d, ...p }))} disabled={saving} />
          <PolicyDetails policy={policy} />
        </div>
        <div className="border-t border-border p-4">
          {error && (
            <p role="alert" className="mb-2 text-sm text-bad">
              {error}
            </p>
          )}
          {!connected && <p className="mb-2 text-sm text-warn">Reconnect to apply changes.</p>}
          <div className="flex justify-end gap-2">
            <Button onClick={close}>Cancel</Button>
            <Button variant="primary" disabled={!dirty || saving || !connected} onClick={() => void apply()}>
              {saving && <Spinner />} Apply preferences
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
