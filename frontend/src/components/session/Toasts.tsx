"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { cx } from "@/components/ui";

export interface Toast {
  id: string;
  text: string;
  essential: boolean;
}

/**
 * Application toasts. Nonessential toasts are held while in-app focus mode is on;
 * essential ones (errors, connection, break suggestions) always show.
 */
export function useToasts(focusOn: boolean) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [held, setHeld] = useState(0);
  const timers = useRef(new Map<string, ReturnType<typeof setTimeout>>());

  const dismiss = useCallback((id: string) => {
    setToasts((t) => t.filter((x) => x.id !== id));
    clearTimeout(timers.current.get(id));
    timers.current.delete(id);
  }, []);

  const push = useCallback(
    (text: string, essential = false) => {
      if (!essential && focusOn) {
        setHeld((n) => n + 1);
        return;
      }
      const id = `${Date.now()}-${Math.random()}`;
      setToasts((t) => [...t.slice(-3), { id, text, essential }]);
      timers.current.set(id, setTimeout(() => dismiss(id), essential ? 8000 : 4500));
    },
    [focusOn, dismiss],
  );

  useEffect(() => {
    if (!focusOn) setHeld(0);
  }, [focusOn]);

  return { toasts, push, dismiss, held };
}

export function ToastStack({ toasts, dismiss }: { toasts: Toast[]; dismiss: (id: string) => void }) {
  return (
    <div className="pointer-events-none fixed bottom-4 right-4 z-30 flex w-80 max-w-[calc(100vw-2rem)] flex-col gap-2">
      {toasts.map((t) => (
        <div key={t.id} className={cx("pointer-events-auto flex items-start justify-between gap-3 rounded-lg border bg-surface p-3 text-sm shadow-lg", t.essential ? "border-warn" : "border-border")}>
          <span>{t.text}</span>
          <button type="button" className="text-muted" aria-label="Dismiss notification" onClick={() => dismiss(t.id)}>
            ✕
          </button>
        </div>
      ))}
    </div>
  );
}
