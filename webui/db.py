"""SQLite database helpers for TaskExchange web UI."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "tasks.db"
TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks" / "examples"
RUNS_PATH = Path(__file__).resolve().parent.parent / "task_runs.jsonl"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                task_type TEXT NOT NULL DEFAULT 'general',
                required_capabilities TEXT NOT NULL DEFAULT '[]',
                state TEXT NOT NULL DEFAULT 'queued',
                winner_agent_id TEXT DEFAULT '',
                score REAL DEFAULT 0.0,
                actual_cost_usd REAL DEFAULT 0.0,
                actual_latency_s REAL DEFAULT 0.0,
                stage_count INTEGER DEFAULT 0,
                subtask_count INTEGER DEFAULT 0,
                failed_subtasks INTEGER DEFAULT 0,
                fabrication_flags INTEGER DEFAULT 0,
                source_file TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                output_text TEXT DEFAULT ''
            )
        """)
        # Migrate: add output_text if it doesn't exist yet (idempotent)
        try:
            conn.execute("ALTER TABLE tasks ADD COLUMN output_text TEXT DEFAULT ''")
        except Exception:
            pass
        conn.commit()


def _title_from_payload(payload: dict[str, Any], task_id: str) -> str:
    desc = payload.get("description", "")
    first = desc.split(".")[0].strip()
    if len(first) > 80:
        first = first[:77] + "..."
    return first or task_id.replace("_", " ").title()


def sync_from_json_files() -> int:
    """Load all task JSON files into DB (upsert based on file content)."""
    if not TASKS_DIR.exists():
        return 0
    synced = 0
    with _conn() as conn:
        for path in sorted(TASKS_DIR.rglob("*.json")):
            try:
                raw = path.read_text()
                payload = json.loads(raw)
            except Exception:
                continue
            task_id = path.stem
            title = _title_from_payload(payload, task_id)
            state = payload.get("state", "queued")
            caps = json.dumps(payload.get("required_capabilities", []))
            updated_at = payload.get("state_updated_at") or datetime.now(timezone.utc).isoformat()
            history = payload.get("state_history", [])
            created_at = (history[0].get("timestamp_utc") if history else None) or updated_at
            conn.execute(
                """
                INSERT INTO tasks (
                    id, title, description, task_type, required_capabilities,
                    state, winner_agent_id, score, actual_cost_usd, actual_latency_s,
                    source_file, created_at, updated_at, payload
                )
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    state=excluded.state,
                    title=excluded.title,
                    winner_agent_id=excluded.winner_agent_id,
                    score=excluded.score,
                    actual_cost_usd=excluded.actual_cost_usd,
                    actual_latency_s=excluded.actual_latency_s,
                    updated_at=excluded.updated_at,
                    payload=excluded.payload
                """,
                (
                    task_id,
                    title,
                    payload.get("description", ""),
                    payload.get("task_type", "general"),
                    caps,
                    state,
                    payload.get("winner_agent_id", ""),
                    float(payload.get("last_score", 0.0)),
                    float(payload.get("last_actual_cost_usd", 0.0)),
                    float(payload.get("last_actual_latency_s", 0.0)),
                    str(path),
                    created_at,
                    updated_at,
                    raw,
                ),
            )
            synced += 1
        conn.commit()
    return synced


def get_all_tasks(state: str | None = None) -> list[dict[str, Any]]:
    with _conn() as conn:
        if state:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE state=? ORDER BY updated_at DESC", (state,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY updated_at DESC"
            ).fetchall()
    return [dict(r) for r in rows]


def get_task(task_id: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
    return dict(row) if row else None


def update_task_state(
    task_id: str,
    state: str,
    *,
    winner_agent_id: str = "",
    score: float = 0.0,
    actual_cost_usd: float = 0.0,
    actual_latency_s: float = 0.0,
    stage_count: int = 0,
    subtask_count: int = 0,
    failed_subtasks: int = 0,
    fabrication_flags: int = 0,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        conn.execute(
            """
            UPDATE tasks SET
                state=?, winner_agent_id=?, score=?, actual_cost_usd=?,
                actual_latency_s=?, stage_count=?, subtask_count=?,
                failed_subtasks=?, fabrication_flags=?, updated_at=?
            WHERE id=?
            """,
            (
                state,
                winner_agent_id,
                score,
                actual_cost_usd,
                actual_latency_s,
                stage_count,
                subtask_count,
                failed_subtasks,
                fabrication_flags,
                now,
                task_id,
            ),
        )
        conn.commit()


def update_task_output(task_id: str, output_text: str) -> None:
    """Persist the final LLM output for a completed task."""
    with _conn() as conn:
        conn.execute(
            "UPDATE tasks SET output_text=? WHERE id=?",
            (output_text, task_id),
        )
        conn.commit()


def get_last_run_for_task(description: str) -> dict[str, Any] | None:
    """Scan task_runs.jsonl and return the most recent run matching description."""
    if not RUNS_PATH.exists():
        return None
    last_run: dict[str, Any] | None = None
    try:
        with RUNS_PATH.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    run = json.loads(line)
                    if run.get("task", {}).get("description", "") == description:
                        last_run = run
                except Exception:
                    continue
    except Exception:
        pass
    return last_run


def insert_task(
    task_id: str,
    title: str,
    payload: dict[str, Any],
    source_file: str = "",
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    caps = json.dumps(payload.get("required_capabilities", []))
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO tasks (
                id, title, description, task_type, required_capabilities,
                state, winner_agent_id, score, actual_cost_usd, actual_latency_s,
                source_file, created_at, updated_at, payload
            )
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                task_id,
                title,
                payload.get("description", ""),
                payload.get("task_type", "general"),
                caps,
                "queued",
                "",
                0.0,
                0.0,
                0.0,
                source_file,
                now,
                now,
                json.dumps(payload),
            ),
        )
        conn.commit()
