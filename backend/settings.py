"""Backend settings. Everything here travels to the dashboard as data (Session.policy),
never as constants in the UI. Override with environment variables when needed."""
from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
SCENARIO_DIR = BACKEND_DIR / "scenarios"

# Proposed v0.1 policy (provisional, see docs/design.md "Runtime and Accuracy").
# Same values as the frontend mock (frontend/src/lib/mock/fixtures.ts: MOCK_POLICY).
POLICY = {
    "policy_version": "policy-0.1",
    "confidence_gate": float(os.environ.get("NEUROASSIST_CONFIDENCE_GATE", 0.70)),
    "entry_persistence_s": 30,
    "exit_persistence_s": 10,
    "cooldown_s": 300,
    "break_expiry_s": 120,
    "focus_lifetime_s": 180,
    "stale_limit_intervals": 2,
}

# EMA over model probabilities: smoothed = alpha * p + (1 - alpha) * smoothed.
# 1.0 disables smoothing. Reset at every discontinuity (new recording, rejected window).
SMOOTHING_ALPHA = float(os.environ.get("NEUROASSIST_SMOOTHING_ALPHA", 0.3))

# Hinss model task used at runtime. "workload_high" (difficult vs easy+medium) matches the
# joint-state rule, which only asks whether workload is high; "workload" is the 3-class model.
# If no complete run exists for the preferred task, the other one is used.
WORKLOAD_TASK = os.environ.get("NEUROASSIST_WORKLOAD_TASK", "workload_high")

# Force a specific trained run per task (a results/<run>.json name). Unset = pick the
# complete run with the best LOSO balanced accuracy that has saved fold models.
WORKLOAD_RUN = os.environ.get("NEUROASSIST_WORKLOAD_RUN") or None
EMOTION_RUN = os.environ.get("NEUROASSIST_EMOTION_RUN") or None

CORS_ORIGINS = os.environ.get(
    "NEUROASSIST_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
).split(",")

TICK_S = 0.1            # runner tick (wall seconds)
MAX_REPLAY_SPEED = 8.0
