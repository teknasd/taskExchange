"""Task runner: wraps the TaskExchange engine for the web UI.

Runs engine.run_task in a thread pool so the FastAPI event loop stays
responsive.  State callbacks post events back to the event loop via
call_soon_threadsafe so the SSE broadcaster is only touched from the
event loop thread.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from taskexchange.config import Settings
from taskexchange.engine import TaskExchange
from taskexchange.models import Task

from webui.db import TASKS_DIR, get_task, update_task_output, update_task_state
from webui.broadcaster import broadcast

logger = logging.getLogger(__name__)


def _sync_run(
    task: Task,
    settings: Settings,
    loop: asyncio.AbstractEventLoop,
    task_id: str,
    source_file: str,
) -> None:
    """Blocking function executed in a thread pool."""

    def _broadcast_ts(event: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(broadcast, event)

    def state_callback(event: str, data: dict[str, Any]) -> None:
        if event == "auctioned":
            update_task_state(
                task_id,
                "auctioned",
                winner_agent_id=data.get("winner_agent_id", ""),
            )
            _broadcast_ts(
                {
                    "type": "state_change",
                    "task_id": task_id,
                    "state": "auctioned",
                    "winner_agent_id": data.get("winner_agent_id", ""),
                    "detail": data,
                }
            )
        elif event == "in_progress":
            update_task_state(
                task_id,
                "in_progress",
                winner_agent_id=data.get("winner_agent_id", ""),
            )
            _broadcast_ts(
                {
                    "type": "state_change",
                    "task_id": task_id,
                    "state": "in_progress",
                    "winner_agent_id": data.get("winner_agent_id", ""),
                    "detail": data,
                }
            )
        elif event == "subtask_update" and data.get("status") == "in_progress":
            update_task_state(task_id, "subtasking")
            _broadcast_ts(
                {
                    "type": "state_change",
                    "task_id": task_id,
                    "state": "subtasking",
                    "detail": data,
                }
            )
        elif event in ("completed", "failed"):
            final_state = "completed" if event == "completed" else "failed"
            update_task_state(
                task_id,
                final_state,
                winner_agent_id=data.get("winner_agent_id", ""),
                score=float(data.get("score", 0.0)),
                actual_cost_usd=float(data.get("actual_cost_usd", 0.0)),
                actual_latency_s=float(data.get("actual_latency_s", 0.0)),
                stage_count=int(data.get("stage_count", 0)),
                subtask_count=int(data.get("subtask_count", 0)),
                failed_subtasks=int(data.get("failed_subtasks", 0)),
                fabrication_flags=int(data.get("fabrication_flags", 0)),
            )
            _broadcast_ts(
                {
                    "type": "state_change",
                    "task_id": task_id,
                    "state": final_state,
                    "winner_agent_id": data.get("winner_agent_id", ""),
                    "score": data.get("score", 0.0),
                    "actual_cost_usd": data.get("actual_cost_usd", 0.0),
                    "actual_latency_s": data.get("actual_latency_s", 0.0),
                    "detail": data,
                }
            )
            _persist_json_state(source_file, task_id, final_state, data)

    exchange = TaskExchange(settings)
    result = asyncio.run(exchange.run_task(task, state_callback=state_callback))
    # Persist output text so the detail view can display it without re-reading JSONL
    if result and getattr(result, "output_text", None):
        update_task_output(task_id, result.output_text)


def _persist_json_state(
    source_file: str, task_id: str, state: str, data: dict[str, Any]
) -> None:
    path = Path(source_file) if source_file else TASKS_DIR / f"{task_id}.json"
    if not path.exists():
        return
    try:
        payload = json.loads(path.read_text())
        payload["state"] = state
        payload["winner_agent_id"] = data.get("winner_agent_id", "")
        payload["last_score"] = data.get("score", 0.0)
        payload["last_actual_cost_usd"] = data.get("actual_cost_usd", 0.0)
        payload["last_actual_latency_s"] = data.get("actual_latency_s", 0.0)
        path.write_text(json.dumps(payload, indent=2))
    except Exception as exc:
        logger.warning("Could not persist JSON state for %s: %s", task_id, exc)


async def run_task_async(task_id: str, settings: Settings) -> None:
    """Async entry point called by FastAPI BackgroundTasks."""
    row = get_task(task_id)
    if not row:
        logger.error("Task %s not found in DB", task_id)
        return

    try:
        payload = json.loads(row["payload"])
        valid_fields = set(Task.model_fields)
        task = Task(**{k: v for k, v in payload.items() if k in valid_fields})
    except Exception as exc:
        logger.error("Failed to parse task %s: %s", task_id, exc)
        update_task_state(task_id, "failed")
        broadcast({"type": "state_change", "task_id": task_id, "state": "failed", "error": str(exc)})
        return

    loop = asyncio.get_running_loop()
    source_file = row.get("source_file", "")
    try:
        await asyncio.to_thread(_sync_run, task, settings, loop, task_id, source_file)
    except Exception as exc:
        logger.error("Task %s execution error: %s", task_id, exc)
        update_task_state(task_id, "failed")
        loop.call_soon_threadsafe(
            broadcast,
            {"type": "state_change", "task_id": task_id, "state": "failed", "error": str(exc)},
        )
