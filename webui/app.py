"""FastAPI web service for TaskExchange Kanban board."""

from __future__ import annotations

import json
import logging
import logging.config
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from webui.broadcaster import broadcast, event_stream
from webui.db import (
    TASKS_DIR,
    get_all_tasks,
    get_last_run_for_task,
    get_task,
    init_db,
    insert_task,
    sync_from_json_files,
    update_task_state,
)

_STATIC = Path(__file__).resolve().parent / "static"

# ---------------------------------------------------------------------------
# Logging – make the taskexchange.* namespace visible in uvicorn's output.
# We attach a handler to the root "taskexchange" logger that re-uses the same
# format as uvicorn so log lines look consistent in the server console.
# ---------------------------------------------------------------------------
def _configure_taskexchange_logging() -> None:
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
    datefmt = "%H:%M:%S"

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))

    te_logger = logging.getLogger("taskexchange")
    te_logger.setLevel(logging.INFO)
    # Only add the handler once (guards against duplicate calls in dev reload).
    if not te_logger.handlers:
        te_logger.addHandler(handler)
    # Don't propagate to the root logger to avoid double-printing with uvicorn.
    te_logger.propagate = False

app = FastAPI(title="TaskExchange UI", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")

_settings = None


def _get_settings():
    global _settings
    if _settings is None:
        from taskexchange.config import Settings
        _settings = Settings.from_env()
    return _settings


@app.on_event("startup")
async def _startup() -> None:
    _configure_taskexchange_logging()
    init_db()
    sync_from_json_files()


# ---------------------------------------------------------------------------
# HTML shell
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((_STATIC / "index.html").read_text())


# ---------------------------------------------------------------------------
# SSE stream
# ---------------------------------------------------------------------------

@app.get("/api/events")
async def sse_events() -> StreamingResponse:
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Tasks API
# ---------------------------------------------------------------------------

@app.get("/api/tasks")
async def list_tasks(state: str | None = Query(default=None)) -> list[dict[str, Any]]:
    sync_from_json_files()
    return get_all_tasks(state)


@app.get("/api/tasks/{task_id}")
async def get_task_endpoint(task_id: str) -> dict[str, Any]:
    row = get_task(task_id)
    if not row:
        raise HTTPException(status_code=404, detail="Task not found")
    return row


@app.get("/api/tasks/{task_id}/detail")
async def get_task_detail(task_id: str) -> dict[str, Any]:
    """Return enriched task detail including last JSONL run (stage traces, bids, output)."""
    row = get_task(task_id)
    if not row:
        raise HTTPException(status_code=404, detail="Task not found")

    payload: dict[str, Any] = {}
    try:
        payload = json.loads(row.get("payload") or "{}")
    except Exception:
        pass

    description = payload.get("description", row.get("description", ""))
    last_run = get_last_run_for_task(description)

    # Try to get agent profile details for the winner
    winner_profile: dict[str, Any] | None = None
    winner_id = row.get("winner_agent_id") or (last_run or {}).get("winner", {}).get("profile_name", "")
    if winner_id:
        try:
            settings = _get_settings()
            from taskexchange.registry import AgentRegistry
            registry = AgentRegistry.from_json_file(settings.profiles_path)
            for agent in registry.agents:
                if agent.profile_name == winner_id:
                    winner_profile = agent.model_dump()
                    break
        except Exception:
            pass

    return {
        "task": row,
        "payload": payload,
        "last_run": last_run,
        "winner_profile": winner_profile,
    }


class CreateTaskRequest(BaseModel):
    title: str = ""
    description: str
    task_type: str = "general"
    required_capabilities: list[str] = []
    max_budget: float = 1.0
    max_latency: float = 30.0
    min_confidence: float = 0.0


@app.post("/api/tasks", status_code=201)
async def create_task(req: CreateTaskRequest) -> dict[str, Any]:
    base_slug = re.sub(r"[^a-z0-9]+", "_", (req.title or req.task_type).lower()).strip("_")
    task_id = f"{base_slug or 'task'}_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc).isoformat()
    payload: dict[str, Any] = {
        "description": req.description,
        "task_type": req.task_type,
        "required_capabilities": req.required_capabilities,
        "constraints": {
            "max_budget": req.max_budget,
            "max_latency": req.max_latency,
            "min_confidence": req.min_confidence,
        },
        "evaluation": {},
        "state": "queued",
        "state_updated_at": now,
    }
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = TASKS_DIR / f"{task_id}.json"
    json_path.write_text(json.dumps(payload, indent=2))
    title = req.title or req.description[:60]
    insert_task(task_id, title, payload, source_file=str(json_path))
    broadcast({"type": "task_created", "task_id": task_id, "state": "queued"})
    return {"task_id": task_id, "state": "queued"}


@app.post("/api/tasks/{task_id}/run")
async def run_task_endpoint(task_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
    row = get_task(task_id)
    if not row:
        raise HTTPException(status_code=404, detail="Task not found")
    if row["state"] in ("in_progress", "auctioned", "subtasking"):
        raise HTTPException(status_code=409, detail="Task is already running")

    try:
        settings = _get_settings()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=f"Engine not configured: {exc}") from exc

    update_task_state(task_id, "queued")
    broadcast({"type": "state_change", "task_id": task_id, "state": "queued"})

    from webui.runner import run_task_async
    background_tasks.add_task(run_task_async, task_id, settings)
    return {"task_id": task_id, "state": "queued", "message": "Task dispatched"}


@app.post("/api/tasks/{task_id}/reset")
async def reset_task(task_id: str) -> dict[str, Any]:
    """Reset a completed/failed task back to queued so it can be re-run."""
    row = get_task(task_id)
    if not row:
        raise HTTPException(status_code=404, detail="Task not found")
    update_task_state(task_id, "queued")
    broadcast({"type": "state_change", "task_id": task_id, "state": "queued"})
    return {"task_id": task_id, "state": "queued"}


# ---------------------------------------------------------------------------
# Profiles API
# ---------------------------------------------------------------------------

@app.get("/api/profiles")
async def list_profiles() -> list[dict[str, Any]]:
    try:
        settings = _get_settings()
    except RuntimeError:
        return []
    from taskexchange.registry import AgentRegistry
    registry = AgentRegistry.from_json_file(settings.profiles_path)
    return [a.model_dump() for a in registry.agents]


# ---------------------------------------------------------------------------
# Stats summary
# ---------------------------------------------------------------------------

@app.get("/api/stats")
async def board_stats() -> dict[str, Any]:
    sync_from_json_files()
    all_tasks = get_all_tasks()
    counts: dict[str, int] = {}
    for t in all_tasks:
        counts[t["state"]] = counts.get(t["state"], 0) + 1
    return {"total": len(all_tasks), "by_state": counts}
