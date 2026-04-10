"""In-memory SSE broadcaster using asyncio queues."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator

# All connected SSE client queues
_subscribers: list[asyncio.Queue] = []


def broadcast(event: dict[str, Any]) -> None:
    """Push an event to all connected SSE clients (must be called from the event loop thread)."""
    for q in _subscribers:
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass


async def event_stream() -> AsyncGenerator[str, None]:
    """Async generator yielding SSE-formatted strings for one connected client."""
    q: asyncio.Queue = asyncio.Queue(maxsize=200)
    _subscribers.append(q)
    try:
        while True:
            try:
                event = await asyncio.wait_for(q.get(), timeout=15.0)
                yield f"data: {json.dumps(event)}\n\n"
            except asyncio.TimeoutError:
                # Keep-alive comment to prevent proxy/browser from closing the connection
                yield ": keepalive\n\n"
    finally:
        try:
            _subscribers.remove(q)
        except ValueError:
            pass
