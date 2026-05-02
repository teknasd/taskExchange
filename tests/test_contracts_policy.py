from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from taskexchange.contracts import artifacts_from_manifest, verify_success_contract
from taskexchange.engine import _build_runtime_plan
from taskexchange.models import Artifact, ExecutionResult, PermissionEnvelope, SuccessContract, Task, TaskStatus
from taskexchange.policy import PolicyViolation, require_url_access, require_write_path
from taskexchange.skills import apply_skill_defaults, match_skill


class ContractTests(unittest.TestCase):
    def test_download_contract_requires_manifest_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            html = root / "page.html"
            md = root / "page.md"
            html.write_text("<html>ok</html>", encoding="utf-8")
            md.write_text("# ok\ncontent", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "saved_count": 1,
                        "failure_count": 0,
                        "saved_files": [{"html_path": str(html), "md_path": str(md), "chars": 12}],
                    }
                ),
                encoding="utf-8",
            )
            task = Task(
                description="download example",
                task_type="download",
                required_capabilities=["web-download"],
                success_contract=SuccessContract(manifest_required=True, min_files=2, allowed_extensions=[".html", ".md"]),
            )
            result = ExecutionResult(
                status=TaskStatus.SUCCESS,
                winner_agent_id="crawler",
                output_text=f"Manifest: {manifest}",
                score=1.0,
                estimated_cost_usd=0.0,
                estimated_latency_s=0.0,
                actual_cost_usd=0.0,
                actual_latency_s=0.0,
            )
            verdict = verify_success_contract(task, result)
            self.assertEqual(verdict["status"], "passed")
            self.assertEqual(len(artifacts_from_manifest(str(manifest))), 3)

    def test_manifest_artifact_is_not_rejected_by_content_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            html = root / "page.html"
            md = root / "page.md"
            manifest = root / "manifest.json"
            html.write_text("<html>ok</html>", encoding="utf-8")
            md.write_text("# ok\ncontent", encoding="utf-8")
            manifest.write_text(
                json.dumps({"saved_files": [{"html_path": str(html), "md_path": str(md)}]}),
                encoding="utf-8",
            )
            task = Task(
                description="download example",
                task_type="download",
                required_capabilities=["web-download"],
                success_contract=SuccessContract(
                    manifest_required=True,
                    min_files=1,
                    allowed_extensions=[".html", ".md"],
                ),
            )
            result = ExecutionResult(
                status=TaskStatus.SUCCESS,
                winner_agent_id="crawler",
                output_text=f"Manifest: {manifest}",
                score=1.0,
                estimated_cost_usd=0.0,
                estimated_latency_s=0.0,
                actual_cost_usd=0.0,
                actual_latency_s=0.0,
                artifacts=[Artifact(artifact_type="manifest", path=str(manifest))],
            )
            verdict = verify_success_contract(task, result)
            self.assertEqual(verdict["status"], "passed")


class PolicyTests(unittest.TestCase):
    def test_domain_and_write_root_enforced(self) -> None:
        permissions = PermissionEnvelope(allowed_domains=["example.com"], write_roots=["/tmp/taskexchange-test"])
        require_url_access("https://example.com/a", permissions)
        with self.assertRaises(PolicyViolation):
            require_url_access("https://not-example.com/a", permissions)
        require_write_path(Path("/tmp/taskexchange-test/out/file.md"), permissions)
        with self.assertRaises(PolicyViolation):
            require_write_path(Path("/tmp/elsewhere/file.md"), permissions)


class SkillTests(unittest.TestCase):
    def test_skill_defaults_are_applied(self) -> None:
        skill = {
            "name": "DownloadSkill",
            "matches": ["example.com"],
            "default_task_type": "download",
            "default_capabilities": ["web-download"],
            "default_permissions": {"allowed_domains": ["example.com"]},
            "default_contract": {"manifest_required": True},
        }
        payload = {"description": "download https://example.com", "task_type": "general"}
        matched = match_skill(payload, [skill])
        updated = apply_skill_defaults(payload, matched)
        self.assertEqual(updated["task_type"], "download")
        self.assertIn("web-download", updated["required_capabilities"])
        self.assertTrue(updated["success_contract"]["manifest_required"])


class PlanningTests(unittest.TestCase):
    def test_download_and_summarize_builds_multi_stage_plan(self) -> None:
        task = Task(
            description="https://example.com/page download and summarize this",
            task_type="download",
            required_capabilities=["web-download"],
        )
        stages = [step["stage"] for step in _build_runtime_plan(task)["steps"]]
        self.assertEqual(stages, ["retrieve", "download", "summarize", "verify"])


if __name__ == "__main__":
    unittest.main()
