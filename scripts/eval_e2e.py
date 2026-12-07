"""End-to-end evaluation of the replay system (model → joint state → policy → action).

Runs scenarios offline through the real backend engine (backend/engine.py) with the
trained fold models, on a simulated clock so a 4-minute scenario takes seconds, and reports:

    trigger precision     actions fired while the TRUE joint state matched the action / all actions
    trigger recall        true focus / overload episodes (≥ 30 s) that got their action / all episodes
    false triggers / hour actions fired while the true state did not match, per hour of replay
    onset-to-action delay seconds from the true state's onset to the action (includes 30 s persistence)
    processing latency    per 2 s interval, window available → decision (p50 / p95 / max), measured
    webhook latency       each action is POSTed as JSON to --webhook-url (default: a local receiver)
                          and the round trip is timed (p50 / p95, success rate)

The "true" joint state comes from the recordings' labels (Hinss condition, GAMEEMO game) through
the same rule the policy uses. Two scenario sets:

    shipped    backend/scenarios/*.json with predictor "model" (hand-picked showcase subjects)
    generated  one pair per held-out Hinss subject (1-15) with a GAMEEMO subject, two templates:
               focus_then_overload: easy → difficult workload, positive → negative game
                                    (expects one focus mode and one break)
               medium_negative:     medium workload with a negative game for 3 min
                                    (expects nothing; any action is a false trigger)
               Not hand-picked, so this is the fair estimate of the false-trigger rate.

    python scripts/eval_e2e.py                               # all, local webhook receiver
    python scripts/eval_e2e.py --set shipped
    python scripts/eval_e2e.py --gates 0.55 0.6 0.7               # confidence-gate sensitivity
    python scripts/eval_e2e.py --webhook-url https://hooks.slack.com/services/...   --webhook-limit 5
Writes results/e2e_eval.json and prints Markdown tables.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import predictors  # noqa: E402
from backend.engine import SessionEngine  # noqa: E402
from backend.replay import Scenario, Track, load_scenarios  # noqa: E402
from src.config import CFG  # noqa: E402

PREFS = {"automatic_actions_enabled": True, "focus_mode_enabled": True,
         "break_suggestions_enabled": True, "slack_enabled": False}
TARGET = {"focus_mode": "productive_focus", "break_suggestion": "overload"}
GRACE_S = 10.0   # an action up to this long after an episode ends still counts for it


# ---------------------------------------------------------------- ground truth
def true_state(sc: Scenario, t: float) -> str:
    _, w = sc.active_track("workload", t)
    _, e = sc.active_track("emotion", t)
    if w is None or e is None:
        return "unknown"
    high = w.true_label == "high"
    pos = e.true_label == "positive"
    return {(True, True): "productive_focus", (True, False): "overload",
            (False, True): "ordinary_work", (False, False): "negative_unclear"}[(high, pos)]


def episodes(sc: Scenario, state: str, min_len: float) -> list[tuple[float, float]]:
    out, start = [], None
    n = int(sc.duration_s / sc.interval_s)
    for i in range(n + 1):
        t = i * sc.interval_s
        on = i < n and true_state(sc, t) == state
        if on and start is None:
            start = t
        if not on and start is not None:
            if t - start >= min_len:
                out.append((start, t))
            start = None
    return out


# ---------------------------------------------------------------- scenarios
def generated_scenarios() -> list[Scenario]:
    w_run, e_run = predictors.chosen_run("workload"), predictors.chosen_run("emotion")
    hinss = sorted(int(k[1:]) for k in w_run["folds"])
    gameemo = sorted(int(k[1:]) for k in e_run["folds"])
    out = []
    for i, h in enumerate(hinss):
        g = gameemo[i % len(gameemo)]
        pos, neg = ("G4", "G3") if i % 2 == 0 else ("G2", "G1")
        out.append(Scenario(
            scenario_id=f"gen-focus-overload-h{h:02d}-g{g:02d}", name="generated", description="",
            duration_s=240, interval_s=2.0, predictor="model",
            tracks=[Track("workload", h, "easy", 0, 0, 1), Track("workload", h, "diff", 60, 0, 1),
                    Track("emotion", g, pos, 0, 0), Track("emotion", g, neg, 130, 0)]))
        g2 = gameemo[(i + 7) % len(gameemo)]
        out.append(Scenario(
            scenario_id=f"gen-medium-negative-h{h:02d}-g{g2:02d}", name="generated", description="",
            duration_s=180, interval_s=2.0, predictor="model",
            tracks=[Track("workload", h, "medium", 0, 0, 2), Track("emotion", g2, neg, 0, 0)]))
    return out


def shipped_scenarios() -> list[Scenario]:
    return [copy.deepcopy(s) for s in load_scenarios().values() if s.predictor == "model"]


# ---------------------------------------------------------------- webhook
class _Receiver(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


def local_receiver() -> tuple[str, HTTPServer]:
    srv = HTTPServer(("127.0.0.1", 0), _Receiver)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_port}/webhook", srv


def post_webhook(url: str, action: dict, timeout: float = 5.0) -> tuple[bool, float]:
    body = {"text": f"NeuroAssist (simulated replay): {action['action_type'].replace('_', ' ')} — "
                    f"{action.get('reason_text', '')}"}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ok = 200 <= r.status < 300
    except Exception:
        ok = False
    return ok, 1000 * (time.perf_counter() - t0)


# ---------------------------------------------------------------- run
class FakeClock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def run_one(sc: Scenario, webhook: str | None, budget: list[int], gate: float | None = None) -> dict:
    sc = copy.deepcopy(sc)
    if gate is not None:
        sc.confidence_gate = gate
    clk = FakeClock()
    eng = SessionEngine(sc, dict(PREFS), 1.0, clock=clk)
    hooks = []
    seen = set()

    def on_event(ev):
        a = ev["data"] if ev["type"] == "action.updated" else None
        if a and a["status"] == "succeeded" and a["action_id"] not in seen and webhook and budget[0] > 0:
            seen.add(a["action_id"])
            budget[0] -= 1
            hooks.append(post_webhook(webhook, a))

    eng.subscribers.append(on_event)
    eng.start()
    while not eng.finished:
        clk.t += 0.1
        eng.tick()
    s = eng.summary()
    actions = [a for a in s["actions"] if a["action_type"] in TARGET]
    correct = [a for a in actions if true_state(sc, a["scenario_time_s"] - sc.interval_s) == TARGET[a["action_type"]]]
    eps, caught, delays = 0, 0, []
    for atype, state in TARGET.items():
        for (on, off) in episodes(sc, state, 30.0):
            eps += 1
            hit = [a for a in actions if a["action_type"] == atype and on <= a["scenario_time_s"] <= off + GRACE_S]
            if hit:
                caught += 1
                delays.append(hit[0]["scenario_time_s"] - on)
    preds = [e["data"] for e in eng.events if e["type"] == "prediction.created"]
    invalid = {t: sum(p["quality"] != "valid" for p in preds if p["task"] == t) /
              max(sum(p["task"] == t for p in preds), 1) for t in ("workload", "emotion")}
    gated = {t: sum(p["quality"] == "valid" and p["label"] == "unknown" for p in preds if p["task"] == t) /
             max(sum(p["task"] == t for p in preds), 1) for t in ("workload", "emotion")}
    return {"scenario_id": sc.scenario_id, "duration_s": s["processed_duration_s"],
            "invalid_window_fraction": invalid, "below_gate_fraction": gated,
            "actions": len(actions), "correct": len(correct), "false": len(actions) - len(correct),
            "episodes": eps, "caught": caught, "delays_s": delays,
            "unknown_s": s["unknown_duration_s"], "latency_ms": eng.latencies_ms,
            "webhooks": hooks, "model_versions": s["model_versions"]}


def aggregate(rows: list[dict]) -> dict:
    hours = sum(r["duration_s"] for r in rows) / 3600
    acts = sum(r["actions"] for r in rows)
    cor = sum(r["correct"] for r in rows)
    eps = sum(r["episodes"] for r in rows)
    caught = sum(r["caught"] for r in rows)
    lat = np.concatenate([r["latency_ms"] for r in rows]) if rows else np.array([])
    hooks = [h for r in rows for h in r["webhooks"]]
    hook_ms = np.array([ms for ok, ms in hooks if ok])
    delays = [d for r in rows for d in r["delays_s"]]
    pct = lambda a, q: round(float(np.percentile(a, q)), 2) if len(a) else None  # noqa: E731
    return {
        "scenarios": len(rows), "replay_hours": round(hours, 3),
        "actions": acts, "correct": cor, "false_triggers": acts - cor,
        "trigger_precision": round(cor / acts, 3) if acts else None,
        "episodes": eps, "episodes_caught": caught,
        "trigger_recall": round(caught / eps, 3) if eps else None,
        "false_triggers_per_hour": round((acts - cor) / hours, 2) if hours else None,
        "onset_to_action_s": {"median": pct(delays, 50), "max": pct(delays, 100)},
        "invalid_windows": {t: round(float(np.mean([r["invalid_window_fraction"][t] for r in rows])), 3)
                            for t in ("workload", "emotion")},
        "below_gate": {t: round(float(np.mean([r["below_gate_fraction"][t] for r in rows])), 3)
                       for t in ("workload", "emotion")},
        "unknown_fraction": round(sum(r["unknown_s"] for r in rows) / max(sum(r["duration_s"] for r in rows), 1), 3),
        "processing_latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95), "max": pct(lat, 100),
                                  "intervals": int(len(lat))},
        "webhook": {"posted": len(hooks), "succeeded": int(sum(ok for ok, _ in hooks)),
                    "p50_ms": pct(hook_ms, 50), "p95_ms": pct(hook_ms, 95)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["all", "shipped", "generated"], default="all")
    ap.add_argument("--webhook-url", help="POST each action here (default: a local receiver on 127.0.0.1)")
    ap.add_argument("--webhook-limit", type=int, default=1000, help="max webhooks to send (keep small for Slack)")
    ap.add_argument("--gates", type=float, nargs="*", help="confidence gates to compare (default: the policy gate)")
    ap.add_argument("--out", type=Path, default=CFG["results_dir"] / "e2e_eval.json")
    a = ap.parse_args()

    if predictors.chosen_run("workload") is None or predictors.chosen_run("emotion") is None:
        sys.exit("No trained runs found in results/ (see docs/MODEL_EVALUATION.md).")
    srv = None
    url = a.webhook_url
    if not url:
        url, srv = local_receiver()
    sets = {"shipped": shipped_scenarios, "generated": generated_scenarios}
    chosen = list(sets) if a.set == "all" else [a.set]
    budget = [a.webhook_limit]
    report = {"models": predictors.status(), "policy_gate": None,
              "webhook_target": "local receiver (HTTP stack only)" if srv else "external URL", "sets": {}}
    t0 = time.time()
    from backend.settings import POLICY
    gates = a.gates or [None]
    for name in chosen:
        scenarios = sets[name]()
        for gate in gates:
            rows = []
            for sc in scenarios:
                r = run_one(sc, url, budget, gate)
                rows.append(r)
                print(f"  {name:9s} gate {gate or POLICY['confidence_gate']:.2f} {r['scenario_id']:36s} actions "
                      f"{r['actions']} (false {r['false']}) episodes caught {r['caught']}/{r['episodes']}", flush=True)
            key = name if gate is None else f"{name} @ gate {gate:.2f}"
            report["sets"][key] = {"gate": gate or POLICY["confidence_gate"], "summary": aggregate(rows), "scenarios": [
                {k: v for k, v in r.items() if k not in ("latency_ms", "webhooks")} for r in rows]}
    if srv:
        srv.shutdown()
    report["policy_gate"] = POLICY["confidence_gate"]
    report["elapsed_s"] = round(time.time() - t0, 1)
    a.out.write_text(json.dumps(report, indent=1, default=float))

    print(f"\nModels: workload {report['models']['workload']['run']}, emotion {report['models']['emotion']['run']}; "
          f"gate {report['policy_gate']}; webhook target: {report['webhook_target']}\n")
    print("| Set | Scenarios | Replay h | Actions | False triggers | Trigger precision | Trigger recall | "
          "False triggers / h | Onset→action median (s) | Unknown time | Emotion windows rejected / below gate | "
          "Processing p50 / p95 (ms) | Webhook p50 / p95 (ms) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, d in report["sets"].items():
        s = d["summary"]
        wh = s["webhook"]
        print(f"| {name} | {s['scenarios']} | {s['replay_hours']} | {s['actions']} | {s['false_triggers']} | "
              f"{s['trigger_precision']} | {s['trigger_recall']} ({s['episodes_caught']}/{s['episodes']}) | "
              f"{s['false_triggers_per_hour']} | {s['onset_to_action_s']['median']} | {100 * s['unknown_fraction']:.0f}% | "
              f"{100 * s['invalid_windows']['emotion']:.0f}% / {100 * s['below_gate']['emotion']:.0f}% | "
              f"{s['processing_latency_ms']['p50']} / {s['processing_latency_ms']['p95']} | "
              f"{wh['p50_ms']} / {wh['p95_ms']} ({wh['succeeded']}/{wh['posted']} ok) |")
    print(f"\nwritten {a.out} ({report['elapsed_s']} s)")


if __name__ == "__main__":
    main()
