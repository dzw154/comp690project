"""Backend replay service: policy run with a fake clock, plus the HTTP API.

    .venv/bin/python tests/test_backend.py      (needs cache/ from scripts/preprocess.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.engine import SessionEngine  # noqa: E402
from backend.replay import load_scenarios  # noqa: E402

PREFS = {"automatic_actions_enabled": True, "focus_mode_enabled": True,
         "break_suggestions_enabled": True, "slack_enabled": False}


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def run(scenario_id: str, prefs=PREFS, until: float | None = None) -> SessionEngine:
    clk = Clock()
    eng = SessionEngine(load_scenarios()[scenario_id], dict(prefs), 1.0, clock=clk)
    eng.start()
    while not eng.finished and (until is None or eng.session["elapsed_s"] < until):
        clk.t += 0.1
        eng.tick()
    return eng


def test_stub_scenario_triggers_focus_then_break():
    eng = run("stub-focus-then-overload")
    s = eng.summary()
    assert all(e["matched"] for e in s["expected_actions"]), s["expected_actions"]
    brk = [a for a in s["actions"] if a["action_type"] == "break_suggestion"]
    assert brk and brk[0]["suggestion"], "break suggestion must carry what to do"
    seqs = [e["seq"] for e in eng.events]
    assert seqs == list(range(1, len(seqs) + 1)), "seq must be gap-free and increasing"


def test_break_disabled_is_suppressed():
    eng = run("stub-focus-then-overload", {**PREFS, "break_suggestions_enabled": False})
    s = eng.summary()
    assert not [a for a in s["actions"] if a["action_type"] == "break_suggestion"]
    assert s["suppressed_decisions"].get("category_disabled", 0) >= 1


def test_negative_valence_alone_never_suggests_a_break():
    eng = run("replay-negative-light-work")
    assert not [a for a in eng.actions.values() if a["action_type"] == "break_suggestion"]


def test_pause_for_break_pauses_replay():
    clk = Clock()
    eng = SessionEngine(load_scenarios()["stub-focus-then-overload"], dict(PREFS), 1.0, clock=clk)
    eng.start()
    brk = None
    while brk is None and not eng.finished:
        clk.t += 0.1
        eng.tick()
        brk = next((a for a in eng.actions.values() if a["action_type"] == "break_suggestion"
                    and "pause_for_break" in a["allowed_responses"]), None)
    assert brk is not None
    eng.respond(brk["action_id"], "pause_for_break")
    for _ in range(5):
        clk.t += 0.1
        eng.tick()
    assert eng.session["status"] == "paused"
    assert not brk["desired_state"]["break_suggestion_visible"]


def test_http_api():
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as c:
        sc = c.get("/api/v1/scenarios").json()
        assert {s["scenario_id"] for s in sc} >= {"stub-focus-then-overload", "replay-focus-then-overload"}
        r = c.post("/api/v1/sessions", json={"scenario_id": "stub-focus-then-overload", "replay_speed": 8},
                   headers={"Idempotency-Key": "t1"})
        assert r.status_code == 201
        sid = r.json()["session_id"]
        again = c.post("/api/v1/sessions", json={"scenario_id": "stub-focus-then-overload"},
                       headers={"Idempotency-Key": "t1"})
        assert again.json()["session_id"] == sid
        snap = c.get(f"/api/v1/sessions/{sid}").json()
        assert snap["session"]["status"] == "running" and snap["session"]["data_mode"] == "eeg_replay"
        assert c.get("/api/v1/sessions/nope").json()["error"]["code"] == "session_not_found"
        assert c.post(f"/api/v1/sessions/{sid}/commands", json={"command": "resume"}).status_code == 409
        assert c.post(f"/api/v1/sessions/{sid}/commands", json={"command": "pause"}).status_code == 202
        assert c.post("/api/v1/sessions", json={}).json()["error"]["code"] == "validation_error"


def test_trained_models_binary_workload():
    """Trained-model replay (contract v0.3): the binary high-workload model reports
    not_high / high, the default 0.70 gate applies, and the scenario's declared actions
    fire. Skipped when no trained fold models exist on this machine."""
    from backend import predictors

    run_info = predictors.chosen_run("workload")
    if run_info is None or predictors.chosen_run("emotion") is None:
        print("skip test_trained_models_binary_workload (no trained runs in results/)")
        return
    eng = run("replay-focus-then-overload")
    s = eng.summary()
    assert eng.session["policy"]["confidence_gate"] == 0.70
    labels = {e["data"]["label"] for e in eng.events
              if e["type"] == "prediction.created" and e["data"]["task"] == "workload"}
    if run_info["model_task"] == "workload_high":
        assert labels <= {"not_high", "high", "unknown"}, labels
    assert all(e["matched"] for e in s["expected_actions"]), s["expected_actions"]
    quiet = run("replay-negative-light-work").summary()
    assert "break_suggestion" not in quiet["actions_by_type"], quiet["actions_by_type"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
