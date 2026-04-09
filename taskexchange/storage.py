"""Persistence helpers for TaskExchange run history."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def append_jsonl(path: str, payload: dict[str, Any]) -> None:
    """Append one JSON record to a .jsonl file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")
