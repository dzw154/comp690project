"use client";

import type { PolicyConfig, Preferences } from "@/lib/contract/types";
import { Switch } from "@/components/ui";

export function PreferencesForm({
  value,
  onChange,
  pendingKeys = [],
  disabled,
}: {
  value: Preferences;
  onChange: (patch: Partial<Preferences>) => void;
  pendingKeys?: (keyof Preferences)[];
  disabled?: boolean;
}) {
  return (
    <div className="space-y-4">
      <Switch
        label="Automatic actions"
        description="When off, replay and predictions continue; new actions are suppressed and explained."
        checked={value.automatic_actions_enabled}
        onChange={(v) => onChange({ automatic_actions_enabled: v })}
        pending={pendingKeys.includes("automatic_actions_enabled")}
        disabled={disabled}
      />
      <Switch
        label="In-app focus mode"
        description="Holds this app's nonessential notifications during a sustained possible-focus state. Does not change system notifications."
        checked={value.focus_mode_enabled}
        onChange={(v) => onChange({ focus_mode_enabled: v })}
        pending={pendingKeys.includes("focus_mode_enabled")}
        disabled={disabled}
      />
      <Switch
        label="Break suggestions"
        description="A dismissible suggestion after sustained high workload with negative valence."
        checked={value.break_suggestions_enabled}
        onChange={(v) => onChange({ break_suggestions_enabled: v })}
        pending={pendingKeys.includes("break_suggestions_enabled")}
        disabled={disabled}
      />
      <Switch label="Slack status (P1)" description="Not connected. External integrations stay off in this build." checked={false} onChange={() => {}} disabled />
    </div>
  );
}

export function PolicyDetails({ policy }: { policy: PolicyConfig }) {
  const rows: [string, string][] = [
    ["Policy version", policy.policy_version],
    ["Confidence gate", policy.confidence_gate.toFixed(2)],
    ["Entry persistence", `${policy.entry_persistence_s} s of scenario time`],
    ["Exit persistence", `${policy.exit_persistence_s} s of scenario time`],
    ["Cooldown per action", `${policy.cooldown_s / 60} min`],
    ["Break suggestion expiry", `${policy.break_expiry_s} s`],
    ["Focus mode lifetime", `${policy.focus_lifetime_s} s`],
  ];
  return (
    <div>
      <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Configured policy (read-only)</h3>
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
        {rows.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-muted">{k}</dt>
            <dd className="tabular-nums">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-2 text-xs text-muted">Provisional engineering settings, not validated physiological cut-offs. Threshold editing is P1.</p>
    </div>
  );
}
