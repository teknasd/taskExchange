"""Success-contract verification for TaskExchange tasks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from taskexchange.models import Artifact, ExecutionResult, SuccessContract, Task


def _manifest_path_from_output(output_text: str) -> str:
    match = re.search(r"Manifest:\s*(.+)", output_text)
    if not match:
        return ""
    return match.group(1).strip()


def _load_manifest(path: str) -> tuple[dict[str, Any] | None, str]:
    if not path:
        return None, "manifest path missing"
    manifest_path = Path(path)
    if not manifest_path.exists():
        return None, f"manifest does not exist: {path}"
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8")), ""
    except Exception as exc:  # noqa: BLE001
        return None, f"manifest is not valid JSON: {exc}"


def _artifact_paths(result: ExecutionResult, manifest: dict[str, Any] | None) -> list[str]:
    paths = [artifact.path for artifact in result.artifacts]
    if manifest:
        for item in manifest.get("saved_files", []) or []:
            for key in ("html_path", "md_path", "path"):
                value = item.get(key)
                if value:
                    paths.append(str(value))
    seen: set[str] = set()
    unique: list[str] = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def verify_success_contract(task: Task, result: ExecutionResult) -> dict[str, Any]:
    """Return structured contract verdict for a completed candidate result."""
    contract: SuccessContract = task.success_contract
    if (
        task.task_type == "download"
        or "web-download" in set(task.required_capabilities)
    ) and not any(
        [
            contract.requires_artifacts,
            contract.manifest_required,
            contract.min_files,
            contract.allowed_extensions,
            contract.min_text_chars_per_file,
        ]
    ):
        contract = SuccessContract(
            requires_artifacts=True,
            manifest_required=True,
            min_files=1,
            allowed_extensions=[".html", ".md"],
            verify_paths_exist=True,
            min_text_chars_per_file=1,
        )
    if not any(
        [
            contract.requires_artifacts,
            contract.manifest_required,
            contract.min_files,
            contract.allowed_extensions,
            contract.min_text_chars_per_file,
        ]
    ):
        return {"status": "passed", "reasons": [], "artifact_count": len(result.artifacts)}

    reasons: list[str] = []
    manifest: dict[str, Any] | None = None
    manifest_path = _manifest_path_from_output(result.output_text)
    if contract.manifest_required:
        manifest, error = _load_manifest(manifest_path)
        if error:
            reasons.append(error)
    elif manifest_path:
        manifest, _ = _load_manifest(manifest_path)

    paths = _artifact_paths(result, manifest)
    if contract.requires_artifacts and not paths:
        reasons.append("no artifact paths were produced")
    if len(paths) < contract.min_files:
        reasons.append(f"artifact count {len(paths)} < required {contract.min_files}")

    existing_paths: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        if contract.verify_paths_exist and not path.exists():
            reasons.append(f"artifact missing: {raw_path}")
            continue
        if path.name == "manifest.json":
            if path.exists():
                existing_paths.append(str(path))
            continue
        if contract.allowed_extensions and path.suffix not in set(contract.allowed_extensions):
            reasons.append(f"artifact extension not allowed: {raw_path}")
        if contract.min_text_chars_per_file and path.suffix in {".md", ".txt", ".html"} and path.exists():
            try:
                if len(path.read_text(encoding="utf-8", errors="ignore")) < contract.min_text_chars_per_file:
                    reasons.append(f"artifact too small: {raw_path}")
            except Exception as exc:  # noqa: BLE001
                reasons.append(f"could not inspect artifact {raw_path}: {exc}")
        if path.exists():
            existing_paths.append(str(path))

    status = "failed" if reasons else "passed"
    if not result.output_text.strip():
        status = "needs_input"
        reasons.append("empty output")

    return {
        "status": status,
        "reasons": reasons,
        "manifest_path": manifest_path,
        "artifact_count": len(existing_paths),
        "manifest": manifest or {},
    }


def artifacts_from_manifest(manifest_path: str) -> list[Artifact]:
    manifest, error = _load_manifest(manifest_path)
    if error or not manifest:
        return []
    artifacts: list[Artifact] = []
    for item in manifest.get("saved_files", []) or []:
        for key, artifact_type in (("html_path", "html"), ("md_path", "markdown")):
            value = item.get(key)
            if not value:
                continue
            path = Path(str(value))
            artifacts.append(
                Artifact(
                    artifact_type=artifact_type,
                    path=str(path),
                    label=str(item.get("title", path.name)),
                    size_bytes=path.stat().st_size if path.exists() else 0,
                    metadata={"url": item.get("url", ""), "chars": item.get("chars", 0)},
                )
            )
    manifest_file = Path(manifest_path)
    artifacts.append(
        Artifact(
            artifact_type="manifest",
            path=str(manifest_file),
            label="manifest.json",
            size_bytes=manifest_file.stat().st_size if manifest_file.exists() else 0,
            metadata={
                "saved_count": manifest.get("saved_count", 0),
                "failure_count": manifest.get("failure_count", 0),
                "workspace_path": manifest.get("workspace_path", ""),
                "output_dir": manifest.get("output_dir", ""),
            },
        )
    )
    return artifacts
