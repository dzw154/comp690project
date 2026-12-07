"""FastAPI replay service for the dashboard (Data Model Contract v0.1, prefix /api/v1).

MVP scope: one process, sessions held in memory (lost on restart), no database,
no queue. REST returns snapshots and accepts commands; one SSE stream per session
pushes every event as it is recorded.

Run from the repo root:
    .venv/bin/python -m uvicorn backend.main:app --port 8000
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import APIRouter, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import predictors, settings
from .engine import ApiError, SessionEngine
from .replay import load_scenarios

log = logging.getLogger("neuroassist")

SCENARIOS = load_scenarios()
SESSIONS: dict[str, SessionEngine] = {}
IDEMPOTENCY: dict[str, str] = {}
RUNNERS: dict[str, asyncio.Task] = {}


# ---------------------------------------------------------------- request bodies
class Preferences(BaseModel):
    automatic_actions_enabled: bool = True
    focus_mode_enabled: bool = True
    break_suggestions_enabled: bool = True
    slack_enabled: bool = False


class PreferencesPatch(BaseModel):
    automatic_actions_enabled: bool | None = None
    focus_mode_enabled: bool | None = None
    break_suggestions_enabled: bool | None = None
    slack_enabled: bool | None = None


class CreateSession(BaseModel):
    scenario_id: str
    data_mode: Literal["eeg_replay", "mock"] = "eeg_replay"
    preferences: Preferences = Preferences()
    replay_speed: float = 1.0


class Command(BaseModel):
    command: Literal["pause", "resume", "end"]
    command_id: str | None = None


class Respond(BaseModel):
    response: Literal["pause_for_break", "dismiss", "turn_off_focus", "unhelpful"]
    response_id: str | None = None


# ---------------------------------------------------------------- app
async def _runner(engine: SessionEngine):
    try:
        while not engine.finished:
            engine.tick()
            await asyncio.sleep(settings.TICK_S)
    except Exception:  # a crashed session is reported, not silently frozen
        log.exception("session %s failed", engine.id)
        engine.session["ended_at"] = engine.session["ended_at"] or engine.session["created_at"]
        engine.set_status("failed")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for task, st in predictors.status().items():
        log.warning("%s model: %s", task, st)
    yield
    for t in RUNNERS.values():
        t.cancel()


app = FastAPI(title="NeuroAssist replay API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(ApiError)
async def _api_error(_req: Request, exc: ApiError):
    return JSONResponse(status_code=exc.status,
                        content={"error": {"code": exc.code, "message": exc.message, "details": exc.details}})


@app.exception_handler(RequestValidationError)
async def _validation_error(_req: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": {
        "code": "validation_error", "message": "The request is not valid.",
        "details": json.loads(json.dumps(exc.errors(), default=str))}})


api = APIRouter(prefix="/api/v1")


def _session(session_id: str) -> SessionEngine:
    eng = SESSIONS.get(session_id)
    if eng is None:
        raise ApiError(404, "session_not_found", "Session not found.")
    return eng


def _scenario_payload(sc) -> dict:
    sources = []
    for task, label in (("workload", "Workload"), ("emotion", "Emotion (valence)")):
        tracks = sc.tracks_for(task)
        if not tracks:
            continue
        if sc.predictor == "stub":
            how = "stub predictor (true label + noise, not a model)"
        else:
            run = predictors.chosen_run(task)
            how = f"{run['run_name']} fold models (held-out subject)" if run else "no trained model: stub fallback"
        steps = " → ".join(f"{t.describe()} from {t.scenario_start_s:g} s" for t in tracks)
        sources.append({"task": task, "dataset_id": tracks[0].dataset_id,
                        "description": f"{label}: {steps}. Scored by {how}."})
    return {"scenario_id": sc.scenario_id, "name": sc.name, "description": sc.description,
            "data_mode": "eeg_replay", "duration_s": sc.duration_s, "interval_s": sc.interval_s,
            "sources": sources, "available_actions": ["focus_mode", "break_suggestion"], "simulation": True}


@api.get("/health")
def health():
    running = sum(1 for e in SESSIONS.values() if e.session["status"] in ("running", "paused"))
    return {"api": "ok", "workers": "ok", "db": "not_used", "redis": "not_used",
            "active_sessions": running, "models": predictors.status()}


@api.get("/scenarios")
def list_scenarios():
    return [_scenario_payload(sc) for sc in SCENARIOS.values()]


@api.post("/sessions", status_code=201)
async def create_session(body: CreateSession, idempotency_key: str | None = Header(default=None)):
    if idempotency_key and idempotency_key in IDEMPOTENCY:
        return SESSIONS[IDEMPOTENCY[idempotency_key]].session
    sc = SCENARIOS.get(body.scenario_id)
    if sc is None:
        raise ApiError(404, "scenario_not_found", "That scenario is not available.")
    if body.data_mode != "eeg_replay":
        raise ApiError(422, "validation_error", "Mock sessions run in the browser; this service only replays EEG.")
    speed = min(max(body.replay_speed, 0.25), settings.MAX_REPLAY_SPEED)
    try:
        # Loading fold models and caches takes a moment; keep the event loop free.
        eng = await asyncio.to_thread(SessionEngine, sc, body.preferences.model_dump(), speed)
    except FileNotFoundError as e:
        raise ApiError(503, "dependency_unavailable", str(e))
    if idempotency_key:
        IDEMPOTENCY[idempotency_key] = eng.id
    SESSIONS[eng.id] = eng
    for line in eng.sources():
        log.warning("[%s] %s", eng.id, line)
    eng.start()
    RUNNERS[eng.id] = asyncio.create_task(_runner(eng))
    return eng.session


@api.get("/sessions/{session_id}")
def get_snapshot(session_id: str):
    return _session(session_id).snapshot()


@api.get("/sessions/{session_id}/events")
def get_events(session_id: str, after_seq: int = Query(0, ge=0), limit: int = Query(500, ge=1, le=500)):
    return _session(session_id).events_after(after_seq, limit)


@api.post("/sessions/{session_id}/commands", status_code=202)
def send_command(session_id: str, body: Command):
    _session(session_id).command(body.command)
    return {"command_id": body.command_id, "status": "pending"}


@api.patch("/sessions/{session_id}/preferences")
def patch_preferences(session_id: str, body: PreferencesPatch):
    return _session(session_id).update_preferences(body.model_dump(exclude_none=True))


@api.post("/actions/{action_id}/responses", status_code=201)
def respond(action_id: str, body: Respond):
    for eng in SESSIONS.values():
        if eng.has_action(action_id):
            return eng.respond(action_id, body.response)
    raise ApiError(409, "action_not_respondable", "This action can no longer be answered.")


@api.get("/sessions/{session_id}/summary")
def get_summary(session_id: str):
    return _session(session_id).summary()


def _sse(event: dict) -> str:
    return f"id: {event['seq']}\nevent: {event['type']}\ndata: {json.dumps(event, separators=(',', ':'))}\n\n"


@api.get("/sessions/{session_id}/stream")
async def stream(session_id: str, request: Request, last_event_id: str | None = Header(default=None)):
    eng = _session(session_id)
    queue: asyncio.Queue = asyncio.Queue()
    eng.subscribers.append(queue.put_nowait)
    # On reconnect (Last-Event-ID) replay what was missed; on first connect start from now,
    # the dashboard has just loaded the snapshot and catches up gaps through /events.
    try:
        after = int(last_event_id) if last_event_id else eng.seq
    except ValueError:
        after = eng.seq

    async def gen():
        last = after
        try:
            yield "retry: 2000\n\n"
            for e in eng.events_after(after, 500)["items"]:
                last = e["seq"]
                yield _sse(e)
            while True:
                if await request.is_disconnected():
                    break
                try:
                    e = await asyncio.wait_for(queue.get(), timeout=10)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    if eng.finished:
                        break
                    continue
                if e["seq"] <= last:
                    continue
                last = e["seq"]
                yield _sse(e)
        finally:
            if queue.put_nowait in eng.subscribers:
                eng.subscribers.remove(queue.put_nowait)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


app.include_router(api)
