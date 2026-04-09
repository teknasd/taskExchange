"""Agent profile loading and capability filtering."""

from __future__ import annotations

import json
from pathlib import Path

from taskexchange.models import AgentProfile, Task


class AgentRegistry:
    def __init__(self, agents: list[AgentProfile], source_path: str = "") -> None:
        self.agents = agents
        self.source_path = source_path

    @classmethod
    def from_json_file(cls, path: str | Path) -> "AgentRegistry":
        json_path = Path(path)
        data = json.loads(json_path.read_text(encoding="utf-8"))
        agents = [AgentProfile.model_validate(item) for item in data]
        return cls(agents=agents, source_path=str(json_path))

    def filter_capable(self, task: Task) -> list[AgentProfile]:
        required = set(task.required_capabilities)
        if not required:
            return list(self.agents)
        return [
            agent
            for agent in self.agents
            if required.issubset(set(agent.specs.capabilities))
        ]

    def save_to_json_file(self, path: str | Path | None = None) -> None:
        out_path = Path(path or self.source_path)
        if not str(out_path):
            raise ValueError("No registry output path provided")
        out_path.write_text(
            json.dumps([a.model_dump(mode="json") for a in self.agents], indent=2),
            encoding="utf-8",
        )
