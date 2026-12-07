"""One replay session: EEG windows -> predictions -> joint state -> decision -> action.

This is the authoritative backend counterpart of the frontend's Mock demo engine
(frontend/src/lib/mock/engine.ts). The policy rules are the same, so the dashboard
behaves identically in both modes; only the predictions differ (real fold models on
replayed EEG instead of prepared fixtures).

Everything is synchronous and driven by tick(); main.py calls tick() every 100 ms from
an asyncio task, tests call it with a fake clock. Scenario time drives persistence;
wall time drives action lifetimes and cooldowns (divided by replay speed, as in the mock).
"""
from __future__ import annotations

import copy
import time
from typing import Callable

import numpy as np

from .ids import iso, new_id
from .predictors import Predictor, make_predictor
from .replay import DATASET_IDS, Scenario, Track, window_at
from .settings import POLICY
from .suggestions import break_suggestion

INTERVENTION_STATE = {"productive_focus": "focus_mode", "overload": "break_suggestion"}
JOINT_STATES = ["productive_focus", "overload", "ordinary_work", "negative_unclear", "unknown"]


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details=None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


def is_active(a: dict) -> bool:
    if a["status"] in ("pending", "running", "uncertain", "failed"):
        return True
    if a["status"] == "succeeded":
        return any(a["desired_state"].values())
    return False


def suppression_sentence(reason: str, action_type: str) -> str:
    what = "In-app focus mode" if action_type == "focus_mode" else "A break suggestion"
    return {
        "automation_off": f"{what} would apply, but automatic actions are off.",
        "category_disabled": f"{what} would apply, but this action is disabled in preferences.",
        "manual_override": f"{what} would apply, but you turned it off manually. Re-enable it in preferences.",
        "cooldown": f"{what} was shown recently. Waiting for the cooldown to end.",
        "already_active": f"{what} is already active.",
        "replay_paused": f"{what} would apply, but the replay is paused.",
    }.get(reason, f"{what} was suppressed.")


class SessionEngine:
    def __init__(self, scenario: Scenario, preferences: dict, replay_speed: float = 1.0,
                 clock: Callable[[], float] = time.time, seed: int = 42):
        self.scenario = scenario
        self.clock = clock
        now = clock()
        self.predictors: dict[str, list[Predictor]] = {
            task: [make_predictor(task, tr, scenario.predictor, seed + 101 * i + (0 if task == "workload" else 7))
                   for i, tr in enumerate(scenario.tracks_for(task))]
            for task in ("workload", "emotion")
        }
        first = {t: (p[0] if p else None) for t, p in self.predictors.items()}
        self.session = {
            "session_id": new_id("ses"),
            "scenario_id": scenario.scenario_id,
            "scenario_name": scenario.name,
            "data_mode": "eeg_replay",
            "status": "created",
            "elapsed_s": 0.0,
            "duration_s": scenario.duration_s,
            "replay_speed": replay_speed,
            "simulation": True,
            "preferences": {**preferences, "slack_enabled": False},
            "policy": {**POLICY, **({"confidence_gate": scenario.confidence_gate} if scenario.confidence_gate else {})},
            "model_versions": {t: (p.model_version if p else "none") for t, p in first.items()},
            "preprocessing_versions": {t: (p.preprocessing_version if p else "none") for t, p in first.items()},
            "created_at": iso(now),
            "ended_at": None,
        }
        self.events: list[dict] = []
        self.seq = 0
        self.subscribers: list[Callable[[dict], None]] = []
        self.last_tick = now
        self.next_interval = 0
        self.jobs: list[tuple[float, Callable[[], None]]] = []
        self.stop_at: float | None = None

        self.confirmed = "unknown"
        self.candidate = "unknown"
        self.candidate_since: float | None = None
        self.ever_confirmed = False
        self.active_track: dict[str, int | None] = {"workload": None, "emotion": None}
        self.last_valid: dict[str, dict] = {}

        self.actions: dict[str, dict] = {}
        self.action_jobs: dict[str, list] = {}
        self.cooldown_until: dict[str, float] = {}
        self.manual_overrides: set[str] = set()
        self.latest_predictions: dict[str, dict] = {}
        self.latest_joint_state: dict | None = None
        self.latest_decision: dict | None = None
        self.last_decision_key = ""
        self.responses: list[dict] = []
        self.timeline: list[dict] = []
        self.state_log: list[dict] = []
        self.suppressed_counts: dict[str, int] = {}
        self.latencies_ms: list[float] = []
        self.n_breaks = 0

    @property
    def id(self) -> str:
        return self.session["session_id"]

    def sources(self) -> list[str]:
        out = []
        for task in ("workload", "emotion"):
            for tr, p in zip(self.scenario.tracks_for(task), self.predictors[task]):
                out.append(f"{task} from {tr.scenario_start_s:g}s: {tr.describe()} -> {p.model_version} ({p.note})")
        return out

    # ------------------------------------------------------------ lifecycle
    def start(self):
        self.set_status("running")
        self.last_tick = self.clock()

    @property
    def finished(self) -> bool:
        return self.stop_at is not None and self.clock() >= self.stop_at

    def tick(self):
        now = self.clock()
        dt = now - self.last_tick
        self.last_tick = now
        self.run_jobs(now)
        self.expire_actions(now)
        if self.session["status"] != "running":
            return
        interval = self.scenario.interval_s
        prev = self.session["elapsed_s"]
        self.session["elapsed_s"] = min(self.session["duration_s"], prev + dt * self.session["replay_speed"])
        while (self.next_interval + 1) * interval <= self.session["elapsed_s"] + 1e-9:
            self.process_interval(self.next_interval)
            self.next_interval += 1
        if int(prev) != int(self.session["elapsed_s"]):
            self.emit("session.updated", self.session)   # progress heartbeat, once per scenario second
        if self.session["elapsed_s"] >= self.session["duration_s"]:
            self.finish("completed")

    def finish(self, status: str):
        self.cancel_pending_actions("Session ended before the action started.")
        for a in self.actions.values():
            if a["status"] == "succeeded" and any(a["desired_state"].values()):
                off = {"focus_mode": False} if a["action_type"] == "focus_mode" else {"break_suggestion_visible": False}
                self.update_action(a, desired_state=off, allowed_responses=[])
        self.session["ended_at"] = iso(self.clock())
        self.set_status(status)
        self.stop_at = self.clock() + 15   # let late outcomes land, then the runner stops

    def set_status(self, status: str):
        self.session["status"] = status
        self.emit("session.updated", self.session)

    def schedule(self, delay_s: float, fn: Callable[[], None]):
        job = (self.clock() + delay_s, fn)
        self.jobs.append(job)
        return job

    def run_jobs(self, now: float):
        due = [j for j in self.jobs if j[0] <= now]
        self.jobs = [j for j in self.jobs if j[0] > now]
        for _, fn in sorted(due, key=lambda j: j[0]):
            fn()

    # ------------------------------------------------------------ events
    def emit(self, type_: str, data: dict):
        self.seq += 1
        event = {
            "seq": self.seq,
            "type": type_,
            "session_id": self.id,
            "scenario_time_s": round(self.session["elapsed_s"], 3),
            "emitted_at": iso(self.clock()),
            "data": copy.deepcopy(data),
        }
        self.events.append(event)
        for fn in list(self.subscribers):
            fn(event)

    def events_after(self, after_seq: int, limit: int = 500) -> dict:
        items = [e for e in self.events if e["seq"] > after_seq][: max(1, min(limit, 500))]
        return {"items": items, "next_after_seq": items[-1]["seq"] if items else after_seq}

    def snapshot(self) -> dict:
        return copy.deepcopy({
            "session": self.session,
            "latest_predictions": self.latest_predictions,
            "latest_joint_state": self.latest_joint_state,
            "latest_decision": self.latest_decision,
            "active_actions": [a for a in self.actions.values() if is_active(a)],
            "manual_overrides": sorted(self.manual_overrides),
            "last_seq": self.seq,
        })

    # ------------------------------------------------------------ predictions
    def make_prediction(self, task: str, index: int) -> dict:
        interval = self.scenario.interval_s
        t0 = index * interval
        k, track = self.scenario.active_track(task, t0)
        gate = self.session["policy"]["confidence_gate"]
        base = {
            "event_id": new_id("prd"), "session_id": self.id, "seq": 0, "task": task,
            "interval_index": index, "scenario_start_s": t0, "scenario_end_s": t0 + interval,
            "produced_at": iso(self.clock()),
        }
        unknown = {"label": "unknown", "scores": None, "confidence": None, "confidence_type": None}
        if track is None:
            return {**base, **unknown, "source": self._source(None, None, task),
                    "quality": "missing", "quality_reason": "No recording is scheduled for this interval.",
                    "model_version": "none", "preprocessing_version": "none"}
        pred = self.predictors[task][k]
        if self.active_track[task] != k:          # new recording: smoothing must not carry over
            pred.reset()
            self.active_track[task] = k
        versions = {"model_version": pred.model_version, "preprocessing_version": pred.preprocessing_version}
        source_s = track.source_offset_s + (t0 - track.scenario_start_s)
        win = window_at(track, source_s, pred.sfreq)
        src = self._source(track, win, task)
        if win.status != "ok":
            pred.reset()
            reason = ("Window rejected in preprocessing: peak-to-peak amplitude above 150 µV."
                      if win.status == "rejected" else "The source recording has no more data at this point.")
            return {**base, **unknown, "source": src, **versions,
                    "quality": "invalid" if win.status == "rejected" else "missing", "quality_reason": reason}
        p = pred.predict(win.X, win.ch_names, track)
        scores = {c: round(float(v), 3) for c, v in zip(pred.classes, p)}
        j = int(np.argmax(p))
        conf = round(float(p[j]), 3)
        ok = conf >= gate
        return {
            **base, "source": src, **versions,
            "label": pred.classes[j] if ok else "unknown",
            "scores": scores, "confidence": conf, "confidence_type": pred.confidence_type,
            "quality": "valid",
            "quality_reason": None if ok else f"Model confidence {conf:.2f} is below the {gate:.2f} gate.",
        }

    @staticmethod
    def _source(track: Track | None, win, task: str) -> dict:
        if track is None:
            return {"dataset_id": DATASET_IDS[task], "source_participant_id": "none", "recording_id": "none",
                    "window_id": "none", "source_start_s": None, "source_end_s": None}
        return {"dataset_id": track.dataset_id, "source_participant_id": track.participant_id,
                "recording_id": track.recording_id, "window_id": win.window_id,
                "source_start_s": win.source_start_s, "source_end_s": win.source_start_s + 2.0}

    # ------------------------------------------------------------ interval
    def process_interval(self, index: int):
        t_proc = time.perf_counter()
        interval = self.scenario.interval_s
        t0, t1 = index * interval, (index + 1) * interval

        wp = self.make_prediction("workload", index)
        wp["seq"] = self.seq + 1
        self.emit("prediction.created", wp)
        ep = self.make_prediction("emotion", index)
        ep["seq"] = self.seq + 1
        self.emit("prediction.created", ep)
        self.latest_predictions = {"workload": wp, "emotion": ep}

        # ---- stale-input tolerance: an unusable prediction is bridged by the last valid
        # one for up to policy.stale_limit_intervals intervals; longer gaps become unknown.
        used = {}
        for p in (wp, ep):
            if p["label"] != "unknown":
                self.last_valid[p["task"]] = p
                used[p["task"]] = p
            else:
                held = self.last_valid.get(p["task"])
                fresh = held and index - held["interval_index"] <= self.session["policy"]["stale_limit_intervals"]
                used[p["task"]] = held if fresh else p
        wu, eu = used["workload"], used["emotion"]

        # ---- candidate state
        unknown_reason = unknown_kind = None
        w, v = wu["label"], eu["label"]
        if w == "unknown" or v == "unknown":
            candidate = "unknown"
            bad = [p for p in (wu, eu) if p["label"] == "unknown"]
            unknown_kind = "invalid_input" if any(p["quality"] != "valid" for p in bad) else "low_confidence"
            parts = "; ".join(
                f"{'Workload' if p['task'] == 'workload' else 'Emotion'}: "
                + ("not enough confidence" if p["quality"] == "valid" else "no valid data" if p["quality"] == "missing" else "invalid window")
                for p in bad)
            unknown_reason = (f"Not enough confidence to interpret a joint state ({parts})." if unknown_kind == "low_confidence"
                              else f"Waiting for valid EEG data ({parts}).")
        elif w == "high":
            candidate = "productive_focus" if v == "positive" else "overload"
        else:
            candidate = "ordinary_work" if v == "positive" else "negative_unclear"

        # ---- persistence (scenario time)
        policy = self.session["policy"]
        required = qualifying = None
        transitioned = False
        if candidate == "unknown":
            if self.confirmed != "unknown":
                transitioned = True
            self.confirmed = "unknown"
            self.candidate_since = None           # missing intervals reset persistence
        elif candidate == self.confirmed:
            self.candidate_since = None
        else:
            if self.candidate != candidate or self.candidate_since is None:
                self.candidate_since = t0
            required = policy["entry_persistence_s"] if candidate in INTERVENTION_STATE else policy["exit_persistence_s"]
            qualifying = t1 - self.candidate_since
            if qualifying >= required:
                self.confirmed = candidate
                self.ever_confirmed = True
                transitioned = True
        self.candidate = candidate
        startup = not self.ever_confirmed and candidate != "unknown"
        steady = self.confirmed == candidate

        js = {
            "state_event_id": new_id("jst"), "session_id": self.id, "seq": self.seq + 1,
            "interval_index": index,
            # the predictions this state was built from (a bridged one points at the held event)
            "workload_event_id": None if wu["quality"] == "missing" else wu["event_id"],
            "emotion_event_id": None if eu["quality"] == "missing" else eu["event_id"],
            "scenario_time_s": t1,
            "candidate_state": candidate, "confirmed_state": self.confirmed,
            "candidate_since_s": None if steady else self.candidate_since,
            "qualifying_duration_s": None if steady else qualifying,
            "required_duration_s": None if steady else required,
            "unknown_reason": unknown_reason,
            "policy_version": policy["policy_version"], "simulation": True,
        }
        self.emit("joint_state.updated", js)
        self.latest_joint_state = js
        self.timeline.append({"t": t0, "workload": wp["label"], "valence": ep["label"],
                              "workload_conf": wp["confidence"], "valence_conf": ep["confidence"],
                              "state": self.confirmed})

        d = self.decide(js, transitioned, unknown_kind)
        self.state_log.append({"state": self.confirmed, "startup": startup,
                               "suppression": d["suppression_reason"] if d and d["outcome"] == "suppressed" else None})
        self.latencies_ms.append(1000 * (time.perf_counter() - t_proc))

    def decide(self, js: dict, transitioned: bool, unknown_kind: str | None) -> dict | None:
        suppression = action_type = None
        conf, cand = js["confirmed_state"], js["candidate_state"]
        if conf == "unknown" and cand == "unknown":
            outcome, suppression = "suppressed", unknown_kind or "invalid_input"
            reason = f"{js['unknown_reason'] or 'Input unavailable.'} New interventions are suppressed."
            key = f"unknown:{suppression}"
        elif cand != conf:
            outcome = "waiting"
            required = js["required_duration_s"]
            reason = (f"Candidate state detected. Waiting for {required:g} s of sustained state before considering an action."
                      if cand in INTERVENTION_STATE
                      else f"Waiting for {required:g} s of consistent evidence before confirming the state.")
            key = f"waiting:{cand}"
        elif transitioned and conf in INTERVENTION_STATE:
            action_type = INTERVENTION_STATE[conf]
            gate = self.gate(action_type)
            if gate:
                outcome, suppression, reason = "suppressed", gate, suppression_sentence(gate, action_type)
            else:
                outcome = "action_requested"
                reason = ("The replay has shown sustained high workload with positive valence. Turning on in-app focus mode."
                          if action_type == "focus_mode" else
                          "The replay has shown sustained high workload with negative valence. Suggesting a short break.")
            key = f"transition:{js['state_event_id']}"
        elif conf == "ordinary_work":
            outcome, reason, key = "no_action", "Ordinary working state. No intervention is needed.", "steady:ordinary_work"
        elif conf == "negative_unclear":
            outcome, key = "no_action", "steady:negative_unclear"
            reason = "Negative valence without high workload. No break is suggested based on valence alone."
        else:
            return self.latest_decision          # steady in an intervention state: explanation unchanged

        if key == self.last_decision_key and self.latest_decision:
            return self.latest_decision
        self.last_decision_key = key
        decision = {"decision_id": new_id("dec"), "state_event_id": js["state_event_id"], "outcome": outcome,
                    "suppression_reason": suppression, "reason_text": reason, "scenario_time_s": js["scenario_time_s"]}
        if suppression:
            self.suppressed_counts[suppression] = self.suppressed_counts.get(suppression, 0) + 1
        self.emit("decision.created", decision)
        self.latest_decision = decision
        if outcome == "action_requested" and action_type:
            self.create_action(decision, js, action_type)
        return decision

    def gate(self, action_type: str) -> str | None:
        p = self.session["preferences"]
        if self.session["status"] != "running":
            return "replay_paused"
        if not p["automatic_actions_enabled"]:
            return "automation_off"
        if action_type in self.manual_overrides:
            return "manual_override"
        if action_type == "focus_mode" and not p["focus_mode_enabled"]:
            return "category_disabled"
        if action_type == "break_suggestion" and not p["break_suggestions_enabled"]:
            return "category_disabled"
        if self.cooldown_until.get(action_type, 0) > self.clock():
            return "cooldown"
        if any(a["action_type"] == action_type and is_active(a) and a["status"] != "failed" for a in self.actions.values()):
            return "already_active"
        return None

    # ------------------------------------------------------------ actions
    def scaled(self, seconds: float) -> float:
        return seconds / self.session["replay_speed"]

    def create_action(self, decision: dict, js: dict, action_type: str):
        now = self.clock()
        cooldown = now + self.scaled(self.session["policy"]["cooldown_s"])
        self.cooldown_until[action_type] = cooldown
        suggestion = None
        if action_type == "break_suggestion":
            suggestion = break_suggestion(self.n_breaks)
            self.n_breaks += 1
        action = {
            "action_id": new_id("act"), "decision_id": decision["decision_id"], "action_type": action_type,
            "status": "pending", "reason_text": decision["reason_text"] or "",
            "desired_state": {"focus_mode": True} if action_type == "focus_mode" else {"break_suggestion_visible": True},
            "idempotency_key": f"{self.id}:{js['state_event_id']}:{action_type}",
            "created_at": iso(now), "expires_at": None, "cooldown_until": iso(cooldown),
            "allowed_responses": [], "scenario_time_s": js["scenario_time_s"], "error_category": None,
            "suggestion": suggestion,
        }
        self.actions[action["action_id"]] = action
        self.emit("action.updated", action)

        def run():
            if action["status"] == "pending":
                self.update_action(action, status="running")

        def succeed():
            if action["status"] != "running":
                return
            lifetime = self.session["policy"]["focus_lifetime_s" if action_type == "focus_mode" else "break_expiry_s"]
            allowed = ["turn_off_focus"] if action_type == "focus_mode" else ["pause_for_break", "dismiss"]
            self.update_action(action, status="succeeded", expires_at=iso(self.clock() + self.scaled(lifetime)),
                               allowed_responses=allowed)

        self.action_jobs[action["action_id"]] = [self.schedule(0.3, run), self.schedule(0.6, succeed)]

    def update_action(self, action: dict, **patch):
        action.update(patch)
        ended = self.session["status"] in ("completed", "stopped")
        if ended and patch.get("status") == "succeeded":
            action["allowed_responses"] = []
            action["desired_state"] = {"focus_mode": False} if action["action_type"] == "focus_mode" else {"break_suggestion_visible": False}
        self.emit("action.updated", action)

    def cancel_pending_actions(self, reason: str):
        for a in self.actions.values():
            if a["status"] in ("pending", "running"):
                jobs = self.action_jobs.get(a["action_id"], [])
                self.jobs = [j for j in self.jobs if j not in jobs]
                self.update_action(a, status="cancelled", error_category=reason, allowed_responses=[])

    def expire_actions(self, now: float):
        for a in self.actions.values():
            if (a["status"] in ("succeeded", "uncertain") and a["expires_at"] and is_active(a)
                    and _parse(a["expires_at"]) <= now):
                off = {"focus_mode": False} if a["action_type"] == "focus_mode" else {"break_suggestion_visible": False}
                self.update_action(a, status="expired", allowed_responses=[], desired_state=off)

    # ------------------------------------------------------------ commands
    def command(self, cmd: str):
        s = self.session["status"]

        def invalid():
            raise ApiError(409, "invalid_command_for_status", f"Cannot {cmd} while the session is {s}.")

        if cmd == "pause":
            if s != "running":
                invalid()

            def do_pause():
                if self.session["status"] == "running":
                    self.set_status("paused")
                    self.cancel_pending_actions("Replay was paused before the action started.")
            self.schedule(0.25, do_pause)
        elif cmd == "resume":
            if s != "paused":
                invalid()

            def do_resume():
                if self.session["status"] == "paused":
                    self.last_tick = self.clock()
                    self.set_status("running")
            self.schedule(0.25, do_resume)
        elif cmd == "end":
            if s not in ("running", "paused"):
                invalid()
            self.schedule(0.25, lambda: self.session["status"] in ("running", "paused") and self.finish("stopped"))
        else:
            raise ApiError(422, "validation_error", f"Unknown command {cmd!r}.")

    def update_preferences(self, partial: dict) -> dict:
        before = self.session["preferences"]
        self.session["preferences"] = {**before, **partial, "slack_enabled": False}
        if partial.get("focus_mode_enabled"):
            self.manual_overrides.discard("focus_mode")
        if partial.get("break_suggestions_enabled"):
            self.manual_overrides.discard("break_suggestion")
        if before["automatic_actions_enabled"] and partial.get("automatic_actions_enabled") is False:
            self.cancel_pending_actions("Automatic actions were turned off before the action started.")
        self.emit("preferences.updated", self.session["preferences"])
        on = partial.get("automatic_actions_enabled")
        if on is not None and on != before["automatic_actions_enabled"]:
            decision = {
                "decision_id": new_id("dec"),
                "state_event_id": self.latest_joint_state["state_event_id"] if self.latest_joint_state else "",
                "outcome": "no_action" if on else "suppressed",
                "suppression_reason": None if on else "automation_off",
                "reason_text": ("Automatic actions are on. Earlier suppressed actions are not replayed; a new action needs a new qualifying state."
                                if on else "Automatic actions are off. Predictions continue; new actions are suppressed."),
                "scenario_time_s": self.session["elapsed_s"],
            }
            self.last_decision_key = f"pref:{decision['decision_id']}"
            self.latest_decision = decision
            self.emit("decision.created", decision)
        return dict(self.session["preferences"])

    def has_action(self, action_id: str) -> bool:
        return action_id in self.actions

    def respond(self, action_id: str, response: str) -> dict:
        a = self.actions.get(action_id)
        if not a or response not in a["allowed_responses"]:
            raise ApiError(409, "action_not_respondable", "This action can no longer be answered.")
        r = {"response_id": new_id("rsp"), "action_id": action_id, "response": response, "responded_at": iso(self.clock())}
        self.responses.append(r)
        self.emit("user_response.created", r)
        if response in ("dismiss", "pause_for_break"):
            self.update_action(a, desired_state={"break_suggestion_visible": False}, allowed_responses=[])
            if response == "pause_for_break" and self.session["status"] == "running":
                self.command("pause")
        elif response == "turn_off_focus":
            self.update_action(a, desired_state={"focus_mode": False}, allowed_responses=[])
            self.manual_overrides.add("focus_mode")
            self.session["preferences"] = {**self.session["preferences"], "focus_mode_enabled": False}
            self.emit("preferences.updated", self.session["preferences"])
        return r

    # ------------------------------------------------------------ summary
    def summary(self) -> dict:
        interval = self.scenario.interval_s
        durations = {s: 0.0 for s in JOINT_STATES}
        startup = 0.0
        for s in self.state_log:
            if s["startup"]:
                startup += interval
            else:
                durations[s["state"]] += interval
        by_type: dict[str, dict] = {}
        for a in self.actions.values():
            t = by_type.setdefault(a["action_type"], {"total": 0, "succeeded": 0, "failed": 0, "uncertain": 0, "cancelled": 0, "expired": 0})
            t["total"] += 1
            if a["status"] in ("succeeded", "expired"):
                t["succeeded"] += 1
            for k in ("expired", "failed", "uncertain", "cancelled"):
                if a["status"] == k:
                    t[k] += 1
        responses: dict[str, int] = {}
        for r in self.responses:
            responses[r["response"]] = responses.get(r["response"], 0) + 1
        lat = np.array(self.latencies_ms) if self.latencies_ms else None
        return copy.deepcopy({
            "session_id": self.id, "scenario_id": self.session["scenario_id"],
            "scenario_name": self.session["scenario_name"], "data_mode": "eeg_replay",
            "status": self.session["status"],
            "processed_duration_s": len(self.state_log) * interval,
            "duration_s": self.session["duration_s"],
            "state_durations_s": durations, "startup_interval_s": startup,
            "unknown_duration_s": durations["unknown"],
            "actions_by_type": by_type, "suggestion_responses": responses,
            "suppressed_decisions": self.suppressed_counts,
            "timeline": self.timeline, "actions": list(self.actions.values()),
            "model_versions": self.session["model_versions"],
            "policy_version": self.session["policy"]["policy_version"],
            # Additive fields (not read by the dashboard yet): P0-9 runtime and policy checks.
            "processing_latency_ms": None if lat is None else {
                "p50": round(float(np.percentile(lat, 50)), 2), "p95": round(float(np.percentile(lat, 95)), 2),
                "max": round(float(lat.max()), 2), "intervals": int(len(lat))},
            "expected_actions": self.expected_action_check(),
            "sources": self.sources(),
        })

    def expected_action_check(self) -> list[dict]:
        """Match the scenario's declared expected actions to emitted ones (scenario time)."""
        out = []
        for exp in self.scenario.expected_actions:
            hit = [a for a in self.actions.values() if a["action_type"] == exp["action_type"]
                   and exp["earliest_s"] <= a["scenario_time_s"] <= exp["latest_s"]]
            out.append({**exp, "matched": bool(hit), "at_s": hit[0]["scenario_time_s"] if hit else None})
        return out


def _parse(iso_str: str) -> float:
    from datetime import datetime

    return datetime.fromisoformat(iso_str.replace("Z", "+00:00")).timestamp()
