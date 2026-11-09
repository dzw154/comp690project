"use client";

import type { ComponentProps, ReactNode } from "react";
import type { JointStateLabel } from "@/lib/contract/types";

export function cx(...c: (string | false | null | undefined)[]) {
  return c.filter(Boolean).join(" ");
}

export function Card({ children, className, title, aside, labelledBy }: { children: ReactNode; className?: string; title?: ReactNode; aside?: ReactNode; labelledBy?: string }) {
  return (
    <section aria-labelledby={labelledBy} className={cx("rounded-xl border border-border bg-surface p-4", className)}>
      {(title || aside) && (
        <div className="mb-3 flex items-start justify-between gap-3">
          {title && (
            <h2 id={labelledBy} className="text-sm font-semibold tracking-tight text-muted">
              {title}
            </h2>
          )}
          {aside}
        </div>
      )}
      {children}
    </section>
  );
}

type Variant = "primary" | "secondary" | "ghost" | "danger";
export function Button({ variant = "secondary", className, children, ...rest }: ComponentProps<"button"> & { variant?: Variant }) {
  const styles: Record<Variant, string> = {
    primary: "bg-accent text-accent-fg hover:opacity-90",
    secondary: "border border-border bg-surface hover:bg-surface-2",
    ghost: "hover:bg-surface-2",
    danger: "border border-border bg-surface text-bad hover:bg-surface-2",
  };
  return (
    <button
      type="button"
      className={cx(
        "inline-flex min-h-9 items-center justify-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50",
        styles[variant],
        className,
      )}
      {...rest}
    >
      {children}
    </button>
  );
}

export function Switch({ checked, onChange, label, description, disabled, pending }: { checked: boolean; onChange: (v: boolean) => void; label: string; description?: string; disabled?: boolean; pending?: boolean }) {
  return (
    <label className={cx("flex items-start justify-between gap-4", disabled && "opacity-60")}>
      <span>
        <span className="block text-sm font-medium">{label}</span>
        {description && <span className="block text-xs text-muted">{description}</span>}
      </span>
      <span className="flex shrink-0 items-center gap-2">
        {pending && <span className="text-xs text-muted">Saving…</span>}
        <button
          type="button"
          role="switch"
          aria-checked={checked}
          aria-label={label}
          disabled={disabled || pending}
          onClick={() => onChange(!checked)}
          className={cx(
            "relative h-6 w-11 rounded-full border border-border transition-colors disabled:cursor-not-allowed",
            checked ? "bg-accent" : "bg-surface-2",
          )}
        >
          <span className={cx("absolute left-0 top-0.5 h-4.5 w-4.5 rounded-full bg-white shadow transition-transform", checked ? "translate-x-5.5" : "translate-x-0.5")} />
        </button>
      </span>
    </label>
  );
}

export function Badge({ children, tone = "neutral", className }: { children: ReactNode; tone?: "neutral" | "good" | "warn" | "bad" | "accent"; className?: string }) {
  const tones = {
    neutral: "bg-surface-2 text-muted border-border",
    good: "text-good border-current",
    warn: "text-warn border-current",
    bad: "text-bad border-current",
    accent: "text-accent border-current",
  };
  return <span className={cx("inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium", tones[tone], className)}>{children}</span>;
}

export function SimulatedBadge() {
  return (
    <Badge tone="accent" className="whitespace-nowrap">
      <span aria-hidden>◇</span> Simulated joint state
    </Badge>
  );
}

export const STATE_STYLE: Record<JointStateLabel, { fg: string; bg: string; icon: string }> = {
  productive_focus: { fg: "var(--focus)", bg: "var(--focus-bg)", icon: "◎" },
  overload: { fg: "var(--overload)", bg: "var(--overload-bg)", icon: "▲" },
  ordinary_work: { fg: "var(--ordinary)", bg: "var(--ordinary-bg)", icon: "●" },
  negative_unclear: { fg: "var(--negative)", bg: "var(--negative-bg)", icon: "◆" },
  unknown: { fg: "var(--unknown)", bg: "var(--unknown-bg)", icon: "?" },
};

export function StatePill({ state, text }: { state: JointStateLabel; text: string }) {
  const st = STATE_STYLE[state];
  return (
    <span
      className={cx("inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold", state === "unknown" && "unknown-hatch")}
      style={{ color: st.fg, background: state === "unknown" ? undefined : st.bg, borderColor: st.fg }}
    >
      <span aria-hidden>{st.icon}</span>
      {text}
    </span>
  );
}

export function Meter({ value, label }: { value: number; label: string }) {
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs text-muted">
        <span>{label}</span>
        <span className="tabular-nums">{Math.round(value * 100)}%</span>
      </div>
      <div className="h-1.5 rounded-full bg-surface-2" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(value * 100)} aria-label={label}>
        <div className="h-1.5 rounded-full bg-accent" style={{ width: `${value * 100}%` }} />
      </div>
    </div>
  );
}

export function Spinner() {
  return <span aria-hidden className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-current border-t-transparent" />;
}
