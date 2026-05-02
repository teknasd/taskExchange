"""SQLite database helpers for TaskExchange web UI."""

from __future__ import annotations

import json
import sqlite3
import uuid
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
        conn.execute("""
            CREATE TABLE IF NOT EXISTS task_events (
                id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                stage TEXT DEFAULT '',
                agent_id TEXT DEFAULT '',
                role TEXT DEFAULT 'system',
                content TEXT DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_task_events_task_created
            ON task_events(task_id, created_at)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS task_questions (
                id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                question TEXT NOT NULL,
                required_input TEXT DEFAULT '',
                answer TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'open',
                created_at TEXT NOT NULL,
                answered_at TEXT DEFAULT ''
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_task_questions_task_status
            ON task_questions(task_id, status)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS task_artifacts (
                id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                path TEXT NOT NULL,
                label TEXT DEFAULT '',
                size_bytes INTEGER DEFAULT 0,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_task_artifacts_task_created
            ON task_artifacts(task_id, created_at)
        """)
        # Migrate: add output_text if it doesn't exist yet (idempotent)
        try:
            conn.execute("ALTER TABLE tasks ADD COLUMN output_text TEXT DEFAULT ''")
        except Exception:
            pass
        conn.commit()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
                    description=excluded.description,
                    task_type=excluded.task_type,
                    required_capabilities=excluded.required_capabilities,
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
    now = _now_iso()
    with _conn() as conn:
        conn.execute(
            "UPDATE tasks SET output_text=?, updated_at=? WHERE id=?",
            (output_text, now, task_id),
        )
        conn.commit()


def update_task_payload(task_id: str, payload: dict[str, Any]) -> None:
    """Persist an updated task payload JSON blob."""
    now = _now_iso()
    with _conn() as conn:
        conn.execute(
            "UPDATE tasks SET payload=?, updated_at=? WHERE id=?",
            (json.dumps(payload), now, task_id),
        )
        conn.commit()


def delete_task_records(task_id: str) -> None:
    """Delete task metadata and durable UI records. Artifact files are left on disk."""
    with _conn() as conn:
        conn.execute("DELETE FROM task_events WHERE task_id=?", (task_id,))
        conn.execute("DELETE FROM task_questions WHERE task_id=?", (task_id,))
        conn.execute("DELETE FROM task_artifacts WHERE task_id=?", (task_id,))
        conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))
        conn.commit()


def add_task_event(
    task_id: str,
    event_type: str,
    *,
    stage: str = "",
    agent_id: str = "",
    role: str = "system",
    content: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one durable execution event and return the stored row."""
    row = {
        "id": uuid.uuid4().hex,
        "task_id": task_id,
        "event_type": event_type,
        "stage": stage,
        "agent_id": agent_id,
        "role": role,
        "content": content,
        "metadata": metadata or {},
        "created_at": _now_iso(),
    }
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO task_events (
                id, task_id, event_type, stage, agent_id, role, content, metadata, created_at
            )
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                row["id"],
                row["task_id"],
                row["event_type"],
                row["stage"],
                row["agent_id"],
                row["role"],
                row["content"],
                json.dumps(row["metadata"]),
                row["created_at"],
            ),
        )
        conn.commit()
    return row


def get_task_events(task_id: str, *, limit: int | None = None, offset: int = 0) -> list[dict[str, Any]]:
    with _conn() as conn:
        query = "SELECT * FROM task_events WHERE task_id=? ORDER BY created_at ASC"
        params: list[Any] = [task_id]
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([max(1, int(limit)), max(0, int(offset))])
        rows = conn.execute(
            query,
            params,
        ).fetchall()
    events: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["metadata"] = json.loads(item.get("metadata") or "{}")
        except Exception:
            item["metadata"] = {}
        events.append(item)
    return events


def add_task_artifact(
    task_id: str,
    *,
    artifact_type: str,
    path: str,
    label: str = "",
    size_bytes: int = 0,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "id": uuid.uuid4().hex,
        "task_id": task_id,
        "artifact_type": artifact_type,
        "path": path,
        "label": label,
        "size_bytes": int(size_bytes or 0),
        "metadata": metadata or {},
        "created_at": _now_iso(),
    }
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO task_artifacts (
                id, task_id, artifact_type, path, label, size_bytes, metadata, created_at
            )
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (
                row["id"],
                row["task_id"],
                row["artifact_type"],
                row["path"],
                row["label"],
                row["size_bytes"],
                json.dumps(row["metadata"]),
                row["created_at"],
            ),
        )
        conn.commit()
    return row


def get_task_artifacts(task_id: str) -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM task_artifacts WHERE task_id=? ORDER BY created_at ASC",
            (task_id,),
        ).fetchall()
    artifacts: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["metadata"] = json.loads(item.get("metadata") or "{}")
        except Exception:
            item["metadata"] = {}
        artifacts.append(item)
    return artifacts


def create_task_question(
    task_id: str,
    *,
    question: str,
    required_input: str = "",
) -> dict[str, Any]:
    row = {
        "id": uuid.uuid4().hex,
        "task_id": task_id,
        "question": question,
        "required_input": required_input,
        "answer": "",
        "status": "open",
        "created_at": _now_iso(),
        "answered_at": "",
    }
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO task_questions (
                id, task_id, question, required_input, answer, status, created_at, answered_at
            )
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (
                row["id"],
                row["task_id"],
                row["question"],
                row["required_input"],
                row["answer"],
                row["status"],
                row["created_at"],
                row["answered_at"],
            ),
        )
        conn.commit()
    return row


def get_task_questions(task_id: str) -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM task_questions WHERE task_id=? ORDER BY created_at ASC",
            (task_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_open_question(task_id: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute(
            """
            SELECT * FROM task_questions
            WHERE task_id=? AND status='open'
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (task_id,),
        ).fetchone()
    return dict(row) if row else None


def answer_task_question(task_id: str, question_id: str, answer: str) -> dict[str, Any] | None:
    now = _now_iso()
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM task_questions WHERE id=? AND task_id=?",
            (question_id, task_id),
        ).fetchone()
        if not row:
            return None
        conn.execute(
            """
            UPDATE task_questions
            SET answer=?, status='answered', answered_at=?
            WHERE id=? AND task_id=?
            """,
            (answer, now, question_id, task_id),
        )
        conn.commit()
    updated = dict(row)
    updated["answer"] = answer
    updated["status"] = "answered"
    updated["answered_at"] = now
    return updated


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
