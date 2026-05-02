"""Small lifecycle hook registry for deterministic runtime behavior."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

HookHandler = Callable[[dict[str, Any]], dict[str, Any] | None]


class HookRegistry:
    def __init__(self) -> None:
        self._handlers: dict[str, list[HookHandler]] = defaultdict(list)

    def register(self, event_name: str, handler: HookHandler) -> None:
        self._handlers[event_name].append(handler)

    def run(self, event_name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for handler in self._handlers.get(event_name, []):
            result = handler(dict(payload))
            if result:
                results.append(result)
        return results


hooks = HookRegistry()


def run_hooks(event_name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    return hooks.run(event_name, payload)


def register_hook(event_name: str, handler: HookHandler) -> None:
    hooks.register(event_name, handler)
