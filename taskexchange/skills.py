"""Reusable task recipe matching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_skills(skills_dir: Path) -> list[dict[str, Any]]:
    if not skills_dir.exists():
        return []
    skills: list[dict[str, Any]] = []
    for path in sorted(skills_dir.glob("*.json")):
        try:
            skills.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return skills


def match_skill(payload: dict[str, Any], skills: list[dict[str, Any]]) -> dict[str, Any] | None:
    haystack = " ".join(
        [
            str(payload.get("description", "")),
            str(payload.get("task_type", "")),
            " ".join(payload.get("required_capabilities", []) or []),
        ]
    ).lower()
    for skill in skills:
        matches = [str(item).lower() for item in skill.get("matches", [])]
        if matches and any(match in haystack for match in matches):
            return skill
    return None


def apply_skill_defaults(payload: dict[str, Any], skill: dict[str, Any] | None) -> dict[str, Any]:
    if not skill:
        return payload
    updated = dict(payload)
    caps = list(updated.get("required_capabilities", []) or [])
    for cap in skill.get("default_capabilities", []) or []:
        if cap not in caps:
            caps.append(cap)
    updated["required_capabilities"] = caps
    if skill.get("default_mode") and not updated.get("mode"):
        updated["mode"] = skill["default_mode"]
    if skill.get("default_task_type") and updated.get("task_type") in {"", "general", "reasoning"}:
        updated["task_type"] = skill["default_task_type"]
    permissions = dict(skill.get("default_permissions", {}) or {})
    permissions.update(updated.get("permissions", {}) or {})
    if permissions:
        updated["permissions"] = permissions
    contract = dict(skill.get("default_contract", {}) or {})
    contract.update(updated.get("success_contract", {}) or {})
    if contract:
        updated["success_contract"] = contract
    updated["matched_skill"] = skill.get("name", "")
    return updated
