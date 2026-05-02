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

from webui.db import (
    TASKS_DIR,
    add_task_artifact,
    add_task_event,
    create_task_question,
    get_task,
    update_task_output,
    update_task_payload,
    update_task_state,
)
from webui.broadcaster import broadcast

logger = logging.getLogger(__name__)


def _workspace_for_task(task_id: str) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in task_id).strip("_")
    return Path(__file__).resolve().parent.parent / "workspaces" / (safe_id or "task")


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

    def _record_event(
        event_type: str,
        data: dict[str, Any],
        *,
        role: str = "system",
        content: str = "",
    ) -> dict[str, Any]:
        metadata = dict(data)
        metadata.pop("content", None)
        return add_task_event(
            task_id,
            event_type,
            stage=str(data.get("stage", "")),
            agent_id=str(data.get("agent_id") or data.get("winner_agent_id") or ""),
            role=str(data.get("role", role)),
            content=str(data.get("content", content) or ""),
            metadata=metadata,
        )

    def _broadcast_event(row: dict[str, Any]) -> None:
        _broadcast_ts({"type": "execution_event", "task_id": task_id, "event": row})

    def state_callback(event: str, data: dict[str, Any]) -> None:
        current = get_task(task_id)
        if current and current.get("state") == "cancelled":
            raise RuntimeError("Task cancelled")
        if event == "auctioned":
            _broadcast_event(_record_event("auctioned", data, content="Auction completed."))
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
            _broadcast_event(_record_event("in_progress", data, content="Execution started."))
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
        elif event == "planning":
            _broadcast_event(_record_event("planning", data, content="Plan mode started."))
            update_task_state(task_id, "planning", winner_agent_id=data.get("winner_agent_id", ""))
            _broadcast_ts(
                {
                    "type": "state_change",
                    "task_id": task_id,
                    "state": "planning",
                    "winner_agent_id": data.get("winner_agent_id", ""),
                    "detail": data,
                }
            )
        elif event == "subtask_update" and data.get("status") == "in_progress":
            _broadcast_event(_record_event("subtask_update", data, content="Subtask started."))
            update_task_state(task_id, "subtasking")
            _broadcast_ts(
                {
                    "type": "state_change",
                    "task_id": task_id,
                    "state": "subtasking",
                    "detail": data,
                }
            )
        elif event == "needs_input":
            question = create_task_question(
                task_id,
                question=str(data.get("question", "I need more information before I can continue.")),
                required_input=str(data.get("required_input", "")),
            )
            event_row = _record_event(
                "needs_input",
                {**data, "question_id": question["id"]},
                role="agent",
                content=question["question"],
            )
            _broadcast_event(event_row)
            update_task_state(
                task_id,
                "needs_input",
                winner_agent_id=data.get("winner_agent_id", ""),
                actual_cost_usd=float(data.get("actual_cost_usd", 0.0)),
                actual_latency_s=float(data.get("actual_latency_s", 0.0)),
                stage_count=int(data.get("stage_count", 0)),
                subtask_count=int(data.get("subtask_count", 0)),
            )
            if data.get("output_text"):
                update_task_output(task_id, str(data.get("output_text")))
            _broadcast_ts(
                {
                    "type": "state_change",
                    "task_id": task_id,
                    "state": "needs_input",
                    "winner_agent_id": data.get("winner_agent_id", ""),
                    "question": question,
                    "detail": data,
                }
            )
            _broadcast_ts({"type": "needs_input", "task_id": task_id, "question": question})
            _persist_json_state(source_file, task_id, "needs_input", data)
        elif event == "verifying":
            _broadcast_event(_record_event("verifying", data, content="Contract verification started."))
            update_task_state(task_id, "verifying", winner_agent_id=data.get("winner_agent_id", ""))
            _broadcast_ts(
                {
                    "type": "state_change",
                    "task_id": task_id,
                    "state": "verifying",
                    "winner_agent_id": data.get("winner_agent_id", ""),
                    "detail": data,
                }
            )
        elif event == "artifact_created":
            artifact = add_task_artifact(
                task_id,
                artifact_type=str(data.get("artifact_type", "file")),
                path=str(data.get("path", "")),
                label=str(data.get("label", "")),
                size_bytes=int(data.get("size_bytes", 0) or 0),
                metadata=data.get("metadata", {}) if isinstance(data.get("metadata", {}), dict) else {},
            )
            row = _record_event("artifact_created", {**data, "artifact_id": artifact["id"]})
            _broadcast_event(row)
            _broadcast_ts({"type": "artifact_created", "task_id": task_id, "artifact": artifact})
        elif event == "awaiting_approval":
            _broadcast_event(_record_event("awaiting_approval", data, content="Plan is ready for approval."))
            update_task_state(
                task_id,
                "awaiting_approval",
                winner_agent_id=data.get("winner_agent_id", ""),
                score=float(data.get("score", 0.0)),
                actual_cost_usd=float(data.get("actual_cost_usd", 0.0)),
                actual_latency_s=float(data.get("actual_latency_s", 0.0)),
                stage_count=int(data.get("stage_count", 0)),
            )
            if data.get("output_text"):
                update_task_output(task_id, str(data.get("output_text")))
            _broadcast_ts(
                {
                    "type": "state_change",
                    "task_id": task_id,
                    "state": "awaiting_approval",
                    "winner_agent_id": data.get("winner_agent_id", ""),
                    "detail": data,
                }
            )
            _persist_json_state(source_file, task_id, "awaiting_approval", data)
        elif event in ("completed", "failed", "blocked_by_permission"):
            final_state = (
                "completed"
                if event == "completed"
                else "blocked_by_permission"
                if event == "blocked_by_permission"
                else "failed"
            )
            for artifact_data in data.get("artifacts", []) or []:
                if not isinstance(artifact_data, dict) or not artifact_data.get("path"):
                    continue
                add_task_artifact(
                    task_id,
                    artifact_type=str(artifact_data.get("artifact_type", "file")),
                    path=str(artifact_data.get("path", "")),
                    label=str(artifact_data.get("label", "")),
                    size_bytes=int(artifact_data.get("size_bytes", 0) or 0),
                    metadata=artifact_data.get("metadata", {})
                    if isinstance(artifact_data.get("metadata", {}), dict)
                    else {},
                )
            _broadcast_event(_record_event(final_state, data, content=f"Task {final_state}."))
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
        else:
            event_type = str(data.get("event_type") or event)
            row = _record_event(event_type, data)
            _broadcast_event(row)

    exchange = TaskExchange(settings)
    result = asyncio.run(exchange.run_task(task, state_callback=state_callback))
    # Persist output text so the detail view can display it without re-reading JSONL
    if result and getattr(result, "output_text", None):
        update_task_output(task_id, result.output_text)
        row = _record_event(
            "task_output",
            {
                "agent_id": getattr(result, "winner_agent_id", ""),
                "status": getattr(getattr(result, "status", None), "value", ""),
                "content": result.output_text,
                "cost_usd": getattr(result, "actual_cost_usd", 0.0),
                "latency_s": getattr(result, "actual_latency_s", 0.0),
            },
            role="agent",
        )
        _broadcast_event(row)
        _broadcast_ts({"type": "task_output", "task_id": task_id})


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
        try:
            from taskexchange.skills import apply_skill_defaults, load_skills, match_skill
            skills_dir = Path(__file__).resolve().parent.parent / "skills"
            payload = apply_skill_defaults(payload, match_skill(payload, load_skills(skills_dir)))
        except Exception:
            pass
        workspace_path = _workspace_for_task(task_id)
        workspace_path.mkdir(parents=True, exist_ok=True)
        payload["task_id"] = task_id
        payload["workspace_path"] = str(workspace_path)
        permissions = dict(payload.get("permissions", {}) or {})
        permissions["write_roots"] = [str(workspace_path)]
        payload["permissions"] = permissions
        update_task_payload(task_id, payload)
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
        current = get_task(task_id)
        if current and current.get("state") == "cancelled":
            loop.call_soon_threadsafe(
                broadcast,
                {"type": "state_change", "task_id": task_id, "state": "cancelled", "error": "Task cancelled"},
            )
            return
        logger.error("Task %s execution error: %s", task_id, exc)
        update_task_state(task_id, "failed")
        loop.call_soon_threadsafe(
            broadcast,
            {"type": "state_change", "task_id": task_id, "state": "failed", "error": str(exc)},
        )
