"""CLI for TaskExchange POC."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from taskexchange.config import Settings
from taskexchange.engine import TaskExchange
from taskexchange.models import Task


def _read_task(path: str) -> Task:
    task_data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Task.model_validate(task_data)


def _cmd_health(settings: Settings) -> int:
    exchange = TaskExchange(settings)
    pong = exchange.health_check()
    print(json.dumps({"status": "ok", "ping": pong}, indent=2))
    return 0


def _cmd_run(settings: Settings, task_file: str) -> int:
    exchange = TaskExchange(settings)
    task = _read_task(task_file)
    result = asyncio.run(exchange.run_task(task))
    print(result.model_dump_json(indent=2))
    return 0


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _format_float(value: Any, precision: int = 4) -> str:
    try:
        return f"{float(value):.{precision}f}"
    except (TypeError, ValueError):
        return "-"


def _build_profile_rows(settings: Settings) -> list[dict[str, str]]:
    profiles_raw = json.loads(Path(settings.profiles_path).read_text(encoding="utf-8"))
    history = _read_jsonl(settings.task_history_path)

    win_counts: Counter[str] = Counter()
    last_score: dict[str, float] = {}
    last_seen: dict[str, str] = {}

    for record in history:
        winner = str(record.get("winner", {}).get("profile_name", "")).strip()
        if not winner:
            continue
        win_counts[winner] += 1
        result_score = record.get("result", {}).get("score")
        if isinstance(result_score, (int, float)):
            last_score[winner] = float(result_score)
        last_seen[winner] = str(record.get("timestamp_utc", ""))

    rows: list[dict[str, str]] = []
    latency_weight = 0.1
    for profile in profiles_raw:
        name = str(profile.get("profile_name", ""))
        specs = profile.get("specs", {}) or {}
        stats = profile.get("stats", {}) or {}

        rep = float(stats.get("reputation", 0.0) or 0.0)
        task_count = int(stats.get("task_count", 0) or 0)
        in_cost = float(specs.get("cost_per_1m_input_tokens", 0.0) or 0.0)
        out_cost = float(specs.get("cost_per_1m_output_tokens", 0.0) or 0.0)
        avg_latency = float(specs.get("avg_latency_s", 0.0) or 0.0)
        avg_cost = (in_cost + out_cost) / 2.0
        score_proxy = rep / max(avg_cost + (latency_weight * avg_latency), 1e-6)

        rows.append(
            {
                "profile": name,
                "model": str(profile.get("model_id", "")),
                "reputation": _format_float(rep, precision=4),
                "score_proxy": _format_float(score_proxy, precision=4),
                "in_cost_1m": _format_float(in_cost, precision=4),
                "out_cost_1m": _format_float(out_cost, precision=4),
                "latency_s": _format_float(avg_latency, precision=2),
                "wins": str(win_counts.get(name, 0)),
                "tasks": str(task_count),
                "last_score": _format_float(last_score.get(name, "-"), precision=4),
                "last_seen": last_seen.get(name, "-"),
            }
        )

    rows.sort(key=lambda r: float(r["score_proxy"]), reverse=True)
    return rows


def _render_table(rows: list[dict[str, str]]) -> str:
    headers = [
        "profile",
        "reputation",
        "score_proxy",
        "in_cost_1m",
        "out_cost_1m",
        "latency_s",
        "wins",
        "tasks",
        "last_score",
        "model",
    ]
    widths = {h: len(h) for h in headers}
    for row in rows:
        for h in headers:
            widths[h] = max(widths[h], len(row[h]))

    sep = "-+-".join("-" * widths[h] for h in headers)
    head = " | ".join(h.ljust(widths[h]) for h in headers)
    lines = [head, sep]
    for row in rows:
        lines.append(" | ".join(row[h].ljust(widths[h]) for h in headers))
    return "\n".join(lines)


def _cmd_profiles(settings: Settings, watch: bool, interval: float) -> int:
    while True:
        rows = _build_profile_rows(settings)
        if watch:
            print("\033[2J\033[H", end="")
            print(
                "TaskExchange profile board "
                f"(updates every {interval:.1f}s) "
                f"[history: {settings.task_history_path}]"
            )
        print(_render_table(rows))
        if not watch:
            return 0
        time.sleep(interval)


_TASK_STATES = {
    "queued",
    "planning",
    "awaiting_approval",
    "auctioned",
    "in_progress",
    "subtasking",
    "needs_input",
    "verifying",
    "blocked_by_permission",
    "repairing",
    "cancelled",
    "archived",
    "completed",
    "failed",
}


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_task_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_task_payload(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _set_task_state(path: Path, state: str, **extra: Any) -> dict[str, Any]:
    payload = _read_task_payload(path)
    if state not in _TASK_STATES:
        raise ValueError(f"Unsupported state: {state}")

    payload["state"] = state
    payload["state_updated_at"] = _now_utc_iso()
    payload["last_error"] = ""
    payload.update(extra)

    history = payload.get("state_history", [])
    if not isinstance(history, list):
        history = []
    history.append(
        {
            "state": state,
            "timestamp_utc": payload["state_updated_at"],
            **extra,
        }
    )
    payload["state_history"] = history[-200:]

    _write_task_payload(path, payload)
    return payload


def _discover_task_files(tasks_dir: str) -> list[Path]:
    root = Path(tasks_dir)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.json") if p.is_file())


def _build_task_rows(tasks_dir: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for task_file in _discover_task_files(tasks_dir):
        try:
            payload = _read_task_payload(task_file)
        except Exception as exc:
            rows.append(
                {
                    "task": str(task_file),
                    "state": "failed",
                    "task_type": "-",
                    "caps": "-",
                    "winner": "-",
                    "score": "-",
                    "updated_at": "-",
                    "error": str(exc)[:60],
                }
            )
            continue

        state = str(payload.get("state", "queued"))
        if state not in _TASK_STATES:
            state = "queued"
        caps = payload.get("required_capabilities", [])
        if not isinstance(caps, list):
            caps = []

        rows.append(
            {
                "task": str(task_file),
                "state": state,
                "task_type": str(payload.get("task_type", "-")),
                "stage": str(payload.get("current_stage", "-")),
                "caps": ",".join(str(c) for c in caps) or "-",
                "winner": str(payload.get("winner_agent_id", "-")),
                "score": _format_float(payload.get("last_score", "-"), precision=4),
                "subtasks": str(payload.get("subtask_count", 0)),
                "failed_subtasks": str(payload.get("failed_subtasks", 0)),
                "fabrication_flags": str(payload.get("fabrication_flags", 0)),
                "updated_at": str(payload.get("state_updated_at", "-")),
                "error": str(payload.get("last_error", "-"))[:60],
            }
        )

    state_rank = {
        "in_progress": 0,
        "subtasking": 1,
        "auctioned": 2,
        "planning": 3,
        "verifying": 4,
        "awaiting_approval": 5,
        "needs_input": 6,
        "blocked_by_permission": 7,
        "repairing": 8,
        "cancelled": 9,
        "archived": 10,
        "queued": 11,
        "failed": 12,
        "completed": 13,
    }
    rows.sort(key=lambda r: (state_rank.get(r["state"], 9), r["task"]))
    return rows


def _render_task_table(rows: list[dict[str, str]]) -> str:
    headers = [
        "task",
        "state",
        "task_type",
        "stage",
        "caps",
        "winner",
        "score",
        "subtasks",
        "failed_subtasks",
        "fabrication_flags",
        "updated_at",
        "error",
    ]
    widths = {h: len(h) for h in headers}
    for row in rows:
        for h in headers:
            widths[h] = max(widths[h], len(row[h]))

    sep = "-+-".join("-" * widths[h] for h in headers)
    head = " | ".join(h.ljust(widths[h]) for h in headers)
    lines = [head, sep]
    for row in rows:
        lines.append(" | ".join(row[h].ljust(widths[h]) for h in headers))
    return "\n".join(lines)


def _process_task_file(exchange: TaskExchange, task_file: Path, rerun_completed: bool) -> tuple[str, str]:
    payload = _read_task_payload(task_file)
    current_state = str(payload.get("state", "queued"))
    if current_state not in _TASK_STATES:
        current_state = "queued"

    if current_state == "completed" and not rerun_completed:
        return "skipped", str(task_file)

    _set_task_state(task_file, "queued")
    task = Task.model_validate(payload)

    def state_callback(event: str, data: dict[str, Any]) -> None:
        if event == "auctioned":
            _set_task_state(
                task_file,
                "auctioned",
                winner_agent_id=str(data.get("winner_agent_id", "")),
                auction_bid_count=int(data.get("bid_count", 0)),
                auction_eligible_count=int(data.get("eligible_count", 0)),
                current_stage="analyze",
            )
        elif event == "in_progress":
            _set_task_state(
                task_file,
                "in_progress",
                winner_agent_id=str(data.get("winner_agent_id", "")),
                current_stage=str(data.get("stage", "analyze")),
            )
        elif event == "stage_update":
            _set_task_state(
                task_file,
                "in_progress",
                current_stage=str(data.get("stage", "")),
                stage_status=str(data.get("status", "")),
            )
        elif event == "subtask_update":
            current_count = int(_read_task_payload(task_file).get("subtask_count", 0))
            new_count = current_count
            if str(data.get("status", "")) == "completed":
                new_count += 1
            _set_task_state(
                task_file,
                "in_progress",
                subtask_count=new_count,
            )
        elif event == "completed":
            _set_task_state(
                task_file,
                "completed",
                winner_agent_id=str(data.get("winner_agent_id", "")),
                last_score=float(data.get("score", 0.0) or 0.0),
                last_actual_cost_usd=float(data.get("actual_cost_usd", 0.0) or 0.0),
                last_actual_latency_s=float(data.get("actual_latency_s", 0.0) or 0.0),
                subtask_count=int(data.get("subtask_count", 0)),
                failed_subtasks=int(data.get("failed_subtasks", 0)),
                fabrication_flags=int(data.get("fabrication_flags", 0)),
                current_stage="done",
            )
        elif event == "failed":
            _set_task_state(task_file, "failed", last_error=str(data.get("error", "unknown failure")))

    try:
        result = asyncio.run(exchange.run_task(task, state_callback=state_callback))
        # Ensure final state fields are present even if callback is skipped.
        _set_task_state(
            task_file,
            "completed" if result.status.value == "success" else "failed",
            winner_agent_id=result.winner_agent_id,
            last_score=result.score,
            last_actual_cost_usd=result.actual_cost_usd,
            last_actual_latency_s=result.actual_latency_s,
        )
        return "processed", str(task_file)
    except Exception as exc:
        _set_task_state(task_file, "failed", last_error=str(exc))
        return "failed", str(task_file)


def _process_task_queue(settings: Settings, tasks_dir: str, rerun_completed: bool) -> dict[str, int]:
    exchange = TaskExchange(settings)
    summary = {"processed": 0, "failed": 0, "skipped": 0}

    for task_file in _discover_task_files(tasks_dir):
        try:
            payload = _read_task_payload(task_file)
            state = str(payload.get("state", "queued"))
            if state not in _TASK_STATES:
                _set_task_state(task_file, "queued")
                state = "queued"
            if state == "completed" and not rerun_completed:
                summary["skipped"] += 1
                continue
            status, _ = _process_task_file(exchange, task_file, rerun_completed=rerun_completed)
            summary[status] += 1
        except Exception:
            summary["failed"] += 1
    return summary


def _cmd_tasks(
    settings: Settings,
    *,
    tasks_dir: str,
    watch: bool,
    interval: float,
    run_queue: bool,
    rerun_completed: bool,
    only_failed_subtasks: bool,
    only_fabrication_flags: bool,
) -> int:
    while True:
        summary_text = ""
        if run_queue:
            summary = _process_task_queue(settings, tasks_dir=tasks_dir, rerun_completed=rerun_completed)
            summary_text = (
                f"processed={summary['processed']} failed={summary['failed']} skipped={summary['skipped']}"
            )
        rows = _build_task_rows(tasks_dir)
        if only_failed_subtasks:
            rows = [row for row in rows if int(row.get("failed_subtasks", "0") or 0) > 0]
        if only_fabrication_flags:
            rows = [row for row in rows if int(row.get("fabrication_flags", "0") or 0) > 0]
        if watch:
            print("\033[2J\033[H", end="")
        print(
            "TaskExchange task board "
            f"[dir: {tasks_dir}] "
            f"{'(queue-runner enabled) ' if run_queue else ''}"
            f"{summary_text}"
        )
        print(_render_task_table(rows))
        if not watch:
            return 0
        time.sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser(description="TaskExchange POC CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Verify Bedrock connectivity")

    run_parser = sub.add_parser("run", help="Run one task JSON end-to-end")
    run_parser.add_argument("--task-file", required=True, help="Path to task JSON")

    profiles_parser = sub.add_parser("profiles", help="Show profiles table from live files")
    profiles_parser.add_argument(
        "--watch",
        action="store_true",
        help="Refresh table continuously in terminal",
    )
    profiles_parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Refresh interval in seconds for --watch (default: 2.0)",
    )

    tasks_parser = sub.add_parser(
        "tasks",
        help="Task dashboard + optional queue runner with state persisted in task JSON files",
    )
    tasks_parser.add_argument(
        "--tasks-dir",
        default="tasks/examples",
        help="Directory containing task JSON files (default: tasks/examples)",
    )
    tasks_parser.add_argument(
        "--watch",
        action="store_true",
        help="Refresh dashboard continuously in terminal",
    )
    tasks_parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Refresh interval in seconds for --watch (default: 2.0)",
    )
    tasks_parser.add_argument(
        "--run-queue",
        action="store_true",
        help="Run queued tasks through the agentic graph before rendering each refresh",
    )
    tasks_parser.add_argument(
        "--rerun-completed",
        action="store_true",
        help="Also rerun tasks currently marked as completed",
    )
    tasks_parser.add_argument(
        "--only-failed-subtasks",
        action="store_true",
        help="Show only tasks with failed subtasks in dashboard",
    )
    tasks_parser.add_argument(
        "--only-fabrication-flags",
        action="store_true",
        help="Show only tasks with fabrication flags in dashboard",
    )

    args = parser.parse_args()
    settings = Settings.from_env()

    if args.command == "health":
        return _cmd_health(settings)
    if args.command == "run":
        return _cmd_run(settings, args.task_file)
    if args.command == "profiles":
        return _cmd_profiles(settings, watch=args.watch, interval=max(args.interval, 0.5))
    if args.command == "tasks":
        return _cmd_tasks(
            settings,
            tasks_dir=args.tasks_dir,
            watch=args.watch,
            interval=max(args.interval, 0.5),
            run_queue=args.run_queue,
            rerun_completed=args.rerun_completed,
            only_failed_subtasks=args.only_failed_subtasks,
            only_fabrication_flags=args.only_fabrication_flags,
        )

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
