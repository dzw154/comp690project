"use client";

import { useEffect, useRef, useState } from "react";
import type { FeedEntry } from "@/lib/session/useSession";
import { formatClock } from "@/lib/contract/labels";
import { Button, Card, cx } from "@/components/ui";

const TONE: Record<FeedEntry["tone"], string> = {
  neutral: "text-text",
  good: "text-good",
  warn: "text-warn",
  bad: "text-bad",
};

/** Newest entries at the bottom; only auto-scrolls when the viewer is already at the bottom. */
export function ActivityFeed({ entries }: { entries: FeedEntry[] }) {
  const ref = useRef<HTMLDivElement>(null);
  const [pinned, setPinned] = useState(true);
  const [unseen, setUnseen] = useState(0);
  const prevLen = useRef(entries.length);

  useEffect(() => {
    const el = ref.current;
    const added = entries.length - prevLen.current;
    prevLen.current = entries.length;
    if (!el || added <= 0) return;
    if (pinned) el.scrollTop = el.scrollHeight;
    else setUnseen((n) => n + added);
  }, [entries.length, pinned]);

  function onScroll() {
    const el = ref.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
    setPinned(atBottom);
    if (atBottom) setUnseen(0);
  }

  return (
    <Card
      title="Activity feed"
      labelledBy="feed-h"
      aside={
        unseen > 0 ? (
          <Button
            variant="ghost"
            className="min-h-0 py-0.5 text-xs"
            onClick={() => {
              ref.current?.scrollTo({ top: ref.current.scrollHeight });
              setUnseen(0);
              setPinned(true);
            }}
          >
            {unseen} new ↓
          </Button>
        ) : null
      }
    >
      {entries.length === 0 ? (
        <p className="text-sm text-muted">No activity yet. State changes, actions and your responses appear here.</p>
      ) : (
        <div ref={ref} onScroll={onScroll} className="max-h-72 overflow-auto" tabIndex={0} aria-label="Activity feed entries">
          <table className="w-full text-left text-sm">
            <thead className="sticky top-0 bg-surface text-xs text-muted">
              <tr>
                <th className="py-1 pr-3 font-medium">Time</th>
                <th className="py-1 pr-3 font-medium">State or action</th>
                <th className="hidden py-1 pr-3 font-medium md:table-cell">Reason</th>
                <th className="py-1 font-medium">Outcome</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((e) => (
                <tr key={e.id} className="border-t border-border align-top">
                  <td className="py-1.5 pr-3 tabular-nums text-muted">{e.scenario_time_s !== null ? formatClock(e.scenario_time_s) : "—"}</td>
                  <td className={cx("py-1.5 pr-3 font-medium", TONE[e.tone])}>
                    {e.title}
                    {e.reason && <span className="block text-xs font-normal text-muted md:hidden">{e.reason}</span>}
                  </td>
                  <td className="hidden py-1.5 pr-3 text-muted md:table-cell">{e.reason ?? ""}</td>
                  <td className="py-1.5 text-muted">{e.outcome ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
