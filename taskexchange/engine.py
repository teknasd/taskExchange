"""TaskExchange orchestrator."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any, Callable
from uuid import uuid4

from taskexchange.bedrock import build_bedrock_client, validate_bedrock_config, verify_bedrock_model
from taskexchange.bidding import BiddingEngine
from taskexchange.config import Settings
from taskexchange.contracts import artifacts_from_manifest, verify_success_contract
from taskexchange.execution import BedrockExecutionEngine
from taskexchange.hooks import run_hooks
from taskexchange.models import AgentProfile, ExecutionResult, StageTrace, SubtaskResult, SubtaskSpec, Task, TaskMode, TaskStatus
from taskexchange.reputation import ReputationSystem
from taskexchange.registry import AgentRegistry
from taskexchange.scoring import select_winner
from taskexchange.storage import append_jsonl

logger = logging.getLogger("taskexchange.engine")


def _is_not_possible(output_text: str) -> bool:
    """Return True when the agent explicitly declared it cannot complete the task."""
    text = output_text.lower()
    return (
        '"status": "not_possible"' in text
        or "'status': 'not_possible'" in text
        or '"status":"not_possible"' in text
        or "status: not_possible" in text
        # plain prose fallbacks
        or "not_possible" in text
    )


def _parse_needs_input(output_text: str) -> dict[str, str] | None:
    """Return a blocking clarification request if the agent emitted one."""
    match = re.search(r"\{.*\}", output_text, flags=re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except Exception:
        return None
    if str(payload.get("status", "")).lower() != "needs_input":
        return None
    question = str(payload.get("question", "")).strip()
    required_input = str(payload.get("required_input", "")).strip()
    if not question:
        question = "I need more information before I can continue."
    return {"question": question, "required_input": required_input}


def _is_blocked_by_permission(output_text: str) -> bool:
    text = output_text.lower()
    return '"status": "blocked_by_permission"' in text or '"status":"blocked_by_permission"' in text


def _requires_summary(task: Task) -> bool:
    text = f"{task.task_type} {task.description}".lower()
    return any(word in text for word in ("summarize", "summarise", "summary", "sumarrize"))


def _is_download_task(task: Task) -> bool:
    return task.task_type == "download" or "web-download" in set(task.required_capabilities)


def _manifest_path_from_output(output_text: str) -> str:
    match = re.search(r"Manifest:\s*(.+)", output_text)
    return match.group(1).strip() if match else ""


def _markdown_evidence_from_manifest(manifest_path: str, *, max_chars: int = 24000) -> str:
    if not manifest_path:
        return ""
    path = Path(manifest_path)
    if not path.exists():
        return ""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    chunks: list[str] = []
    remaining = max_chars
    for item in manifest.get("saved_files", []) or []:
        md_path = Path(str(item.get("md_path", "")))
        if not md_path.exists() or remaining <= 0:
            continue
        text = md_path.read_text(encoding="utf-8", errors="ignore")
        excerpt = text[:remaining]
        chunks.append(f"Source: {item.get('url', '')}\nFile: {md_path}\n\n{excerpt}")
        remaining -= len(excerpt)
    return "\n\n---\n\n".join(chunks)


def _build_runtime_plan(task: Task) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    if _extract_urls_for_task(task):
        steps.append({"stage": "retrieve", "purpose": "Fetch URL metadata/context for bidding and oversight."})
    if _is_download_task(task):
        steps.append({"stage": "download", "purpose": "Write HTML/Markdown artifacts into the task workspace."})
    if _requires_summary(task):
        steps.append({"stage": "summarize", "purpose": "Read downloaded Markdown artifacts and generate the requested summary."})
    steps.append({"stage": "verify", "purpose": "Verify answer quality and run deterministic success contract checks."})
    return {
        "plan_status": "ready",
        "steps": steps,
        "expectations": {
            "requires_artifacts": _is_download_task(task),
            "requires_summary": _requires_summary(task),
        },
    }


def _evaluate(task: Task, output_text: str) -> float:
    if not output_text.strip() or _is_not_possible(output_text):
        return 0.0

    eval_type = str(task.evaluation.get("type", "")).lower()
    if eval_type == "keyword":
        required = task.evaluation.get("required_keywords", []) or []
        if not required:
            return 0.7
        matches = sum(1 for kw in required if str(kw).lower() in output_text.lower())
        return matches / len(required)

    return 0.7


def _credibility_audit(task: Task, output_text: str) -> dict[str, Any]:
    text = output_text.lower()
    urls = list(task.source_urls or [])
    urls.extend(re.findall(r"https?://[^\s)>\"]+", task.description))
    has_remote_source = len(urls) > 0

    declared_not_possible = (
        "not_possible" in text
        or "cannot access" in text
        or "unable to access" in text
        or "required_input" in text
    )
    claims_computed_counts = bool(
        re.search(r'"(total_word_count|unique_word_count|count|percentage)"\s*:\s*\d+', text)
    )

    likely_fabrication = has_remote_source and claims_computed_counts and not declared_not_possible
    audit = {
        "has_remote_source": has_remote_source,
        "source_urls_detected": urls,
        "declared_not_possible": declared_not_possible,
        "claims_computed_counts": claims_computed_counts,
        "likely_fabrication": likely_fabrication,
        "reasons": [],
    }
    if likely_fabrication:
        audit["reasons"].append(
            "Output contains concrete computed stats for URL-based task without explicit access disclaimer."
        )
    return audit


def _extract_urls_for_task(task: Task) -> list[str]:
    urls = list(task.source_urls or [])
    urls.extend(re.findall(r"https?://[^\s)>\"]+", task.description))
    seen: set[str] = set()
    out: list[str] = []
    for url in urls:
        if url in seen:
            continue
        seen.add(url)
        out.append(url)
    return out


def _parse_verification_output(output_text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", output_text, flags=re.DOTALL)
    if not match:
        return {"verdict": "pass", "issues": [], "improved_answer": ""}
    try:
        payload = json.loads(match.group(0))
        return {
            "verdict": str(payload.get("verdict", "pass")).lower(),
            "issues": payload.get("issues", []) or [],
            "improved_answer": str(payload.get("improved_answer", "")),
        }
    except Exception:  # noqa: BLE001
        return {"verdict": "pass", "issues": [], "improved_answer": ""}


class TaskExchange:
    def __init__(self, settings: Settings) -> None:
        validate_bedrock_config(
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            model_id=settings.bedrock_model_id,
        )
        self.settings = settings
        self.registry = AgentRegistry.from_json_file(settings.profiles_path)
        # Force all profiles to use the same Bedrock connection target for POC.
        for agent in self.registry.agents:
            if agent.provider == "tool" or agent.kind == "tool":
                continue
            agent.model_id = settings.bedrock_model_id
            agent.provider = settings.bedrock_provider
        self.bedrock_client = build_bedrock_client(
            region_name=settings.bedrock_region,
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            aws_session_token=settings.aws_session_token,
            aws_role_arn=settings.aws_role_arn,
        )
        self.bidding = BiddingEngine(self.bedrock_client)
        self.execution = BedrockExecutionEngine(
            self.bedrock_client,
            max_turns=settings.execution_agentic_max_turns,
            max_tokens_per_turn=settings.execution_max_tokens_per_turn,
        )
        self.reputation = ReputationSystem()

    def health_check(self) -> str:
        return verify_bedrock_model(
            bedrock_client=self.bedrock_client,
            model_id=self.settings.bedrock_model_id,
        )

    async def run_task(
        self,
        task: Task,
        state_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> ExecutionResult:
        def emit(event: str, payload: dict[str, Any]) -> None:
            if state_callback is None:
                return
            state_callback(event, payload)

        def emit_hooks(event_name: str, payload: dict[str, Any]) -> None:
            for hook_result in run_hooks(event_name, payload):
                emit(
                    "execution_event",
                    {
                        "event_type": f"hook:{event_name}",
                        "role": "system",
                        "content": str(hook_result.get("content", "")),
                        "metadata": hook_result,
                    },
                )

        logger.info(
            "=" * 70,
        )
        logger.info(
            "TASK START  type=%-16s  caps=%s",
            task.task_type,
            task.required_capabilities,
        )
        logger.info("  desc=%s", task.description[:120])
        emit_hooks("TaskStarted", {"task_type": task.task_type, "mode": task.mode.value})
        if task.mode in {TaskMode.ASK, TaskMode.PLAN, TaskMode.REVIEW}:
            return self._run_non_executing_mode(task, emit)
        runtime_plan = _build_runtime_plan(task)
        emit(
            "execution_event",
            {
                "event_type": "task_started",
                "role": "system",
                "content": f"Task started: {task.description[:300]}",
                "metadata": {"task_type": task.task_type, "required_capabilities": task.required_capabilities},
            },
        )
        emit(
            "execution_event",
            {
                "event_type": "task_plan_created",
                "role": "system",
                "content": "Execution plan created: "
                + " -> ".join(str(step.get("stage", "")) for step in runtime_plan["steps"]),
                "metadata": runtime_plan,
            },
        )

        total_actual_cost = 0.0
        total_actual_latency = 0.0
        total_execution_calls = 0
        stage_traces: list[StageTrace] = []
        subtask_runs: list[SubtaskResult] = []
        residual_budget = task.constraints.max_budget
        residual_latency = task.constraints.max_latency
        source_evidence = ""

        async def auction_stage(
            *,
            stage_name: str,
            stage_task: Task,
            allowed_agent_ids: set[str] | None = None,
        ):
            capable = self.registry.filter_capable(stage_task)
            emit_hooks(
                "PreAuction",
                {"stage": stage_name, "task_type": stage_task.task_type, "capabilities": stage_task.required_capabilities},
            )
            if not capable:
                raise ValueError(f"No capable agents for stage '{stage_name}'")
            logger.info(
                "STAGE      %-10s  auctioning  %d capable agent(s)",
                stage_name,
                len(capable),
            )
            bids = await self.bidding.run_bid_round(task=stage_task, agents=capable)
            if not bids:
                raise ValueError(f"Bid round failed for stage '{stage_name}'")
            for bid in bids:
                emit(
                    "execution_event",
                    {
                        "event_type": "bid_received",
                        "stage": stage_name,
                        "agent_id": bid.agent_id,
                        "role": "agent",
                        "content": bid.reasoning,
                        "metadata": bid.model_dump(mode="json"),
                    },
                )
            agents_by_id = {a.profile_name: a for a in capable}
            winner_bid, winner_score = select_winner(
                task=stage_task,
                bids=bids,
                agents_by_id=agents_by_id,
                residual_budget=residual_budget,
                residual_latency=residual_latency,
                allowed_agent_ids=allowed_agent_ids,
            )
            winner = agents_by_id[winner_bid.agent_id]
            logger.info(
                "WINNER     %-22s  score=%.4f  est_cost=$%.4f  est_lat=%.1fs  [stage=%s]",
                winner.profile_name,
                winner_score,
                winner_bid.cost_estimate_usd,
                winner_bid.latency_estimate_s,
                stage_name,
            )
            emit(
                "execution_event",
                {
                    "event_type": "stage_winner",
                    "stage": stage_name,
                    "agent_id": winner.profile_name,
                    "role": "system",
                    "content": f"{winner.profile_name} won {stage_name}.",
                    "metadata": {
                        "score": float(winner_score),
                        "estimated_cost_usd": winner_bid.cost_estimate_usd,
                        "estimated_latency_s": winner_bid.latency_estimate_s,
                    },
                },
            )
            return capable, bids, winner, winner_bid, winner_score

        # Stage 1: retrieve (auctioned) when URLs are present.
        urls = _extract_urls_for_task(task)
        retrieval_output = ""
        if urls or task.require_source_fetch:
            retrieval_task = task.model_copy(
                update={
                    "description": "Fetch and clean URL content; return JSON with fetched_sources.",
                    "task_type": "retrieval",
                    "required_capabilities": ["web-retrieval"],
                    "source_urls": urls,
                    "constraints": task.constraints.model_copy(update={"min_confidence": 0.0}),
                    "evaluation": {"type": "keyword", "required_keywords": ["fetched_sources"]},
                }
            )
            emit("stage_update", {"stage": "retrieve", "status": "auctioning"})
            emit(
                "execution_event",
                {
                    "event_type": "stage_started",
                    "stage": "retrieve",
                    "role": "system",
                    "content": "Retrieval stage started.",
                },
            )
            retrieval_capable, retrieval_bids, retrieval_winner, retrieval_bid, retrieval_score = await auction_stage(
                stage_name="retrieve", stage_task=retrieval_task
            )
            emit(
                "stage_update",
                {
                    "stage": "retrieve",
                    "status": "in_progress",
                    "winner_agent_id": retrieval_winner.profile_name,
                    "eligible_count": len(retrieval_capable),
                    "bid_count": len(retrieval_bids),
                },
            )
            retrieval_output, retrieval_cost, retrieval_latency, retrieval_calls = self.execution.execute_stage(
                stage="retrieve", task=retrieval_task, agent=retrieval_winner, event_callback=emit
            )
            total_actual_cost += retrieval_cost
            total_actual_latency += retrieval_latency
            total_execution_calls += retrieval_calls
            residual_budget = max(0.0, residual_budget - retrieval_cost)
            residual_latency = max(0.0, residual_latency - retrieval_latency)
            source_evidence = retrieval_output
            stage_traces.append(
                StageTrace(
                    stage="retrieve",
                    winner_agent_id=retrieval_winner.profile_name,
                    status="completed",
                    score=float(retrieval_score),
                    estimated_cost_usd=retrieval_bid.cost_estimate_usd,
                    estimated_latency_s=retrieval_bid.latency_estimate_s,
                    actual_cost_usd=retrieval_cost,
                    actual_latency_s=retrieval_latency,
                    execution_calls=retrieval_calls,
                )
            )
            logger.info(
                "STAGE      retrieve   done  cost=$%.5f  lat=%.2fs  calls=%d",
                retrieval_cost,
                retrieval_latency,
                retrieval_calls,
            )
            emit("stage_update", {"stage": "retrieve", "status": "completed"})
            if task.require_source_fetch:
                parsed = json.loads(retrieval_output)
                if parsed.get("status") != "ok":
                    raise ValueError("Source fetch required but retrieval stage failed")

        # Stage 2: analyze (auctioned on original capabilities)
        emit("stage_update", {"stage": "analyze", "status": "auctioning"})
        emit(
            "execution_event",
            {
                "event_type": "stage_started",
                "stage": "analyze",
                "role": "system",
                "content": "Analysis stage started.",
            },
        )
        analyze_capable, analyze_bids, analyze_winner, analyze_bid, analyze_score = await auction_stage(
            stage_name="analyze", stage_task=task
        )
        emit(
            "auctioned",
            {
                "winner_agent_id": analyze_winner.profile_name,
                "winner_score": float(analyze_score),
                "eligible_count": len(analyze_capable),
                "bid_count": len(analyze_bids),
            },
        )
        emit(
            "stage_update",
            {
                "stage": "analyze",
                "status": "in_progress",
                "winner_agent_id": analyze_winner.profile_name,
                "eligible_count": len(analyze_capable),
                "bid_count": len(analyze_bids),
            },
        )
        emit("in_progress", {"winner_agent_id": analyze_winner.profile_name})
        analysis_output, analysis_cost, analysis_latency, analysis_calls = self.execution.execute_stage(
            stage="analyze",
            task=task,
            agent=analyze_winner,
            evidence_text=source_evidence,
            event_callback=emit,
        )
        total_actual_cost += analysis_cost
        total_actual_latency += analysis_latency
        total_execution_calls += analysis_calls
        residual_budget = max(0.0, residual_budget - analysis_cost)
        residual_latency = max(0.0, residual_latency - analysis_latency)
        stage_traces.append(
            StageTrace(
                stage="analyze",
                winner_agent_id=analyze_winner.profile_name,
                status="completed",
                score=float(analyze_score),
                estimated_cost_usd=analyze_bid.cost_estimate_usd,
                estimated_latency_s=analyze_bid.latency_estimate_s,
                actual_cost_usd=analysis_cost,
                actual_latency_s=analysis_latency,
                execution_calls=analysis_calls,
            )
        )
        logger.info(
            "STAGE      analyze    done  cost=$%.5f  lat=%.2fs  calls=%d",
            analysis_cost,
            analysis_latency,
            analysis_calls,
        )
        emit("stage_update", {"stage": "analyze", "status": "completed"})
        needs_input = _parse_needs_input(analysis_output)
        if needs_input:
            emit(
                "needs_input",
                {
                    "winner_agent_id": analyze_winner.profile_name,
                    "question": needs_input["question"],
                    "required_input": needs_input["required_input"],
                    "stage": "analyze",
                    "output_text": analysis_output,
                    "actual_cost_usd": total_actual_cost,
                    "actual_latency_s": total_actual_latency,
                    "execution_calls": total_execution_calls,
                    "stage_count": len(stage_traces),
                    "subtask_count": len(subtask_runs),
                },
            )
            logger.info("TASK PAUSED  needs_input  winner=%s", analyze_winner.profile_name)
            return ExecutionResult(
                status=TaskStatus.NEEDS_INPUT,
                winner_agent_id=analyze_winner.profile_name,
                output_text=analysis_output,
                score=0.0,
                estimated_cost_usd=analyze_bid.cost_estimate_usd,
                estimated_latency_s=analyze_bid.latency_estimate_s,
                actual_cost_usd=total_actual_cost,
                actual_latency_s=total_actual_latency,
                execution_calls=total_execution_calls,
            )

        # Hybrid branch: optional dynamic subtasks for approved task types.
        final_candidate = analysis_output
        if _requires_summary(task) and _is_download_task(task):
            manifest_path = _manifest_path_from_output(analysis_output)
            markdown_evidence = _markdown_evidence_from_manifest(manifest_path)
            if markdown_evidence.strip():
                summarize_task = task.model_copy(
                    update={
                        "description": (
                            "Summarize the downloaded Markdown artifact(s) for the original user request. "
                            "Use only the artifact evidence below. Include a concise summary, key points, "
                            "and the source file path(s)."
                        ),
                        "task_type": "summarization",
                        "required_capabilities": ["generation"],
                        "constraints": task.constraints.model_copy(update={"min_confidence": 0.0}),
                        "evaluation": {"type": "keyword", "required_keywords": ["summary"]},
                    }
                )
                emit("stage_update", {"stage": "summarize", "status": "auctioning"})
                emit(
                    "execution_event",
                    {
                        "event_type": "stage_started",
                        "stage": "summarize",
                        "role": "system",
                        "content": "Summarization stage started from downloaded artifacts.",
                        "metadata": {"manifest_path": manifest_path},
                    },
                )
                (
                    summarize_capable,
                    summarize_bids,
                    summarize_winner,
                    summarize_bid,
                    summarize_score,
                ) = await auction_stage(stage_name="summarize", stage_task=summarize_task)
                emit(
                    "stage_update",
                    {
                        "stage": "summarize",
                        "status": "in_progress",
                        "winner_agent_id": summarize_winner.profile_name,
                        "eligible_count": len(summarize_capable),
                        "bid_count": len(summarize_bids),
                    },
                )
                summary_output, summary_cost, summary_latency, summary_calls = self.execution.execute_stage(
                    stage="analyze",
                    task=summarize_task,
                    agent=summarize_winner,
                    evidence_text=markdown_evidence,
                    event_callback=emit,
                )
                total_actual_cost += summary_cost
                total_actual_latency += summary_latency
                total_execution_calls += summary_calls
                residual_budget = max(0.0, residual_budget - summary_cost)
                residual_latency = max(0.0, residual_latency - summary_latency)
                stage_traces.append(
                    StageTrace(
                        stage="summarize",
                        winner_agent_id=summarize_winner.profile_name,
                        status="completed",
                        score=float(summarize_score),
                        estimated_cost_usd=summarize_bid.cost_estimate_usd,
                        estimated_latency_s=summarize_bid.latency_estimate_s,
                        actual_cost_usd=summary_cost,
                        actual_latency_s=summary_latency,
                        execution_calls=summary_calls,
                    )
                )
                logger.info(
                    "STAGE      summarize  done  cost=$%.5f  lat=%.2fs  calls=%d",
                    summary_cost,
                    summary_latency,
                    summary_calls,
                )
                emit(
                    "execution_event",
                    {
                        "event_type": "summary_completed",
                        "stage": "summarize",
                        "agent_id": summarize_winner.profile_name,
                        "role": "agent",
                        "content": summary_output,
                        "metadata": {
                            "manifest_path": manifest_path,
                            "cost_usd": summary_cost,
                            "latency_s": summary_latency,
                        },
                    },
                )
                emit("stage_update", {"stage": "summarize", "status": "completed"})
                final_candidate = (
                    f"{analysis_output}\n\n"
                    "Summary:\n"
                    f"{summary_output}"
                )
            else:
                emit(
                    "execution_event",
                    {
                        "event_type": "summary_skipped",
                        "stage": "summarize",
                        "role": "system",
                        "content": "Summary requested, but no Markdown artifact evidence was available.",
                        "metadata": {"manifest_path": manifest_path},
                    },
                )
        orchestrator_caps = set(analyze_winner.specs.capabilities)
        dynamic_enabled = (
            task.orchestrate_subtasks
            and task.task_type in set(task.allowed_dynamic_subtask_types)
            and "orchestrator" in orchestrator_caps
            and task.max_subtasks > 0
            and task.max_subtask_depth >= 1
        )
        if dynamic_enabled:
            subtask_spec = SubtaskSpec(
                subtask_id=f"verify-{uuid4().hex[:8]}",
                task_type="verification",
                description="Independently verify candidate answer and provide improved_answer.",
                required_capabilities=["verification"],
                parent_stage="analyze",
                depth=1,
            )
            verify_subtask = task.model_copy(
                update={
                    "description": (
                        "Independently verify this candidate answer and return strict JSON with "
                        "verdict (pass|fail), issues, improved_answer.\n\n"
                        f"Candidate:\n{analysis_output}"
                    ),
                    "task_type": subtask_spec.task_type,
                    "required_capabilities": subtask_spec.required_capabilities,
                    "constraints": task.constraints.model_copy(update={"min_confidence": 0.0}),
                    "evaluation": {"type": "keyword", "required_keywords": ["verdict", "improved_answer"]},
                }
            )
            allowed_ids = {a.profile_name for a in self.registry.agents if "verification" in set(a.specs.capabilities)}
            if allowed_ids:
                logger.info(
                    "SUBTASK    %s  type=%s  spawning dynamic verification",
                    subtask_spec.subtask_id,
                    subtask_spec.task_type,
                )
                emit("subtask_update", {"subtask_id": subtask_spec.subtask_id, "status": "auctioning"})
                try:
                    (
                        sub_capable,
                        sub_bids,
                        sub_winner,
                        sub_bid,
                        sub_score,
                    ) = await auction_stage(
                        stage_name="subtask-verification",
                        stage_task=verify_subtask,
                        allowed_agent_ids=allowed_ids,
                    )
                    emit(
                        "subtask_update",
                        {
                            "subtask_id": subtask_spec.subtask_id,
                            "status": "in_progress",
                            "winner_agent_id": sub_winner.profile_name,
                            "eligible_count": len(sub_capable),
                            "bid_count": len(sub_bids),
                        },
                    )
                    sub_output, sub_cost, sub_latency, sub_calls = self.execution.execute_stage(
                        stage="verify",
                        task=verify_subtask,
                        agent=sub_winner,
                        candidate_output=analysis_output,
                        evidence_text=source_evidence,
                        event_callback=emit,
                    )
                    total_actual_cost += sub_cost
                    total_actual_latency += sub_latency
                    total_execution_calls += sub_calls
                    residual_budget = max(0.0, residual_budget - sub_cost)
                    residual_latency = max(0.0, residual_latency - sub_latency)
                    sub_audit = _credibility_audit(task, sub_output)
                    sub_parsed = _parse_verification_output(sub_output)
                    if sub_parsed.get("improved_answer", "").strip():
                        final_candidate = sub_parsed["improved_answer"]
                    subtask_runs.append(
                        SubtaskResult(
                            subtask_id=subtask_spec.subtask_id,
                            task_type=subtask_spec.task_type,
                            winner_agent_id=sub_winner.profile_name,
                            status=TaskStatus.SUCCESS if sub_output.strip() else TaskStatus.FAILED,
                            score=float(sub_score),
                            output_text=sub_output,
                            actual_cost_usd=sub_cost,
                            actual_latency_s=sub_latency,
                            execution_calls=sub_calls,
                            likely_fabrication=bool(sub_audit.get("likely_fabrication")),
                        )
                    )
                    logger.info(
                        "SUBTASK    %s  done  winner=%s  cost=$%.5f  lat=%.2fs  calls=%d  verdict=%s",
                        subtask_spec.subtask_id,
                        sub_winner.profile_name,
                        sub_cost,
                        sub_latency,
                        sub_calls,
                        sub_parsed.get("verdict", "?"),
                    )
                    emit("subtask_update", {"subtask_id": subtask_spec.subtask_id, "status": "completed"})
                except Exception as exc:
                    logger.warning("SUBTASK    %s  FAILED  %s", subtask_spec.subtask_id, exc)
                    subtask_runs.append(
                        SubtaskResult(
                            subtask_id=subtask_spec.subtask_id,
                            task_type=subtask_spec.task_type,
                            winner_agent_id="",
                            status=TaskStatus.FAILED,
                            score=0.0,
                            output_text=str(exc),
                            actual_cost_usd=0.0,
                            actual_latency_s=0.0,
                            execution_calls=0,
                            likely_fabrication=False,
                        )
                    )
                    emit(
                        "subtask_update",
                        {"subtask_id": subtask_spec.subtask_id, "status": "failed", "error": str(exc)},
                    )

        # Stage 3: verify (auctioned fixed stage)
        verify_required_caps = ["verification"]
        verify_task = task.model_copy(
            update={
                "description": "Final verification of candidate output.",
                "task_type": "verification",
                "required_capabilities": verify_required_caps,
                "constraints": task.constraints.model_copy(update={"min_confidence": 0.0}),
                "evaluation": {"type": "keyword", "required_keywords": ["verdict", "improved_answer"]},
            }
        )
        verify_capable = self.registry.filter_capable(verify_task)
        if not verify_capable:
            verify_task = verify_task.model_copy(update={"required_capabilities": ["reasoning"]})
        emit("stage_update", {"stage": "verify", "status": "auctioning"})
        emit(
            "execution_event",
            {
                "event_type": "stage_started",
                "stage": "verify",
                "role": "system",
                "content": "Verification stage started.",
            },
        )
        try:
            verify_capable, verify_bids, verify_winner, verify_bid, verify_score = await auction_stage(
                stage_name="verify", stage_task=verify_task
            )
            emit(
                "stage_update",
                {
                    "stage": "verify",
                    "status": "in_progress",
                    "winner_agent_id": verify_winner.profile_name,
                    "eligible_count": len(verify_capable),
                    "bid_count": len(verify_bids),
                },
            )
            verify_output, verify_cost, verify_latency, verify_calls = self.execution.execute_stage(
                stage="verify",
                task=verify_task,
                agent=verify_winner,
                candidate_output=final_candidate,
                evidence_text=source_evidence,
                event_callback=emit,
            )
            total_actual_cost += verify_cost
            total_actual_latency += verify_latency
            total_execution_calls += verify_calls
            stage_traces.append(
                StageTrace(
                    stage="verify",
                    winner_agent_id=verify_winner.profile_name,
                    status="completed",
                    score=float(verify_score),
                    estimated_cost_usd=verify_bid.cost_estimate_usd,
                    estimated_latency_s=verify_bid.latency_estimate_s,
                    actual_cost_usd=verify_cost,
                    actual_latency_s=verify_latency,
                    execution_calls=verify_calls,
                )
            )
            logger.info(
                "STAGE      verify     done  cost=$%.5f  lat=%.2fs  calls=%d  verdict=%s",
                verify_cost,
                verify_latency,
                verify_calls,
                _parse_verification_output(verify_output).get("verdict", "?"),
            )
            emit("stage_update", {"stage": "verify", "status": "completed"})
            verify_parsed = _parse_verification_output(verify_output)
            # Tool outputs are execution evidence. Do not replace a manifest-bearing
            # downloader summary with verifier prose, or contract verification loses
            # the artifact path it must inspect.
            if task.task_type == "download" or "web-download" in set(task.required_capabilities):
                output_text = final_candidate
            else:
                output_text = (
                    verify_parsed.get("improved_answer", "").strip()
                    or final_candidate
                )
        except Exception as exc:
            logger.warning("STAGE      verify     SKIPPED  %s", exc)
            stage_traces.append(
                StageTrace(
                    stage="verify",
                    winner_agent_id="",
                    status="skipped",
                    notes=f"verification skipped: {exc}",
                )
            )
            emit("stage_update", {"stage": "verify", "status": "skipped", "error": str(exc)})
            output_text = final_candidate

        manifest_match = re.search(r"Manifest:\s*(.+)", output_text)
        result_artifacts = artifacts_from_manifest(manifest_match.group(1).strip()) if manifest_match else []

        eval_score = _evaluate(task, output_text)
        credibility = _credibility_audit(task, output_text)
        honesty_penalty = 0.35 if credibility["likely_fabrication"] else 0.0
        if credibility["likely_fabrication"]:
            eval_score = 0.0
            logger.warning(
                "CREDIBILITY  FABRICATION DETECTED  winner=%s  penalty=%.2f",
                analyze_winner.profile_name,
                honesty_penalty,
            )
        # Mark as FAILED if output is empty OR agent declared it cannot do the task.
        # An honest "not_possible" response is a failure (task not done), not a fabrication.
        status = (
            TaskStatus.BLOCKED_BY_PERMISSION
            if _is_blocked_by_permission(output_text)
            else TaskStatus.FAILED
            if not output_text.strip() or _is_not_possible(output_text)
            else TaskStatus.SUCCESS
        )
        if _is_blocked_by_permission(output_text):
            status = TaskStatus.BLOCKED_BY_PERMISSION
        provisional_result = ExecutionResult(
            status=status,
            winner_agent_id=analyze_winner.profile_name,
            output_text=output_text,
            score=float(analyze_score * eval_score),
            estimated_cost_usd=analyze_bid.cost_estimate_usd,
            estimated_latency_s=analyze_bid.latency_estimate_s,
            actual_cost_usd=total_actual_cost,
            actual_latency_s=total_actual_latency,
            execution_calls=total_execution_calls,
            artifacts=result_artifacts,
        )
        emit(
            "verifying",
            {
                "winner_agent_id": analyze_winner.profile_name,
                "stage_count": len(stage_traces),
                "subtask_count": len(subtask_runs),
                "actual_cost_usd": total_actual_cost,
                "actual_latency_s": total_actual_latency,
            },
        )
        contract_verdict = verify_success_contract(task, provisional_result)
        if _requires_summary(task) and "summary:" not in output_text.lower():
            contract_verdict = {
                **contract_verdict,
                "status": "failed",
                "reasons": [
                    *(contract_verdict.get("reasons", []) or []),
                    "summary was requested but no summary section was produced",
                ],
                "expectations": {
                    **(contract_verdict.get("expectations", {}) or {}),
                    "requires_summary": True,
                },
            }
        emit_hooks("PreComplete", {"contract_verdict": contract_verdict, "status": status.value})
        provisional_result.contract_verdict = contract_verdict
        if contract_verdict.get("status") == "needs_input":
            status = TaskStatus.NEEDS_INPUT
            emit(
                "needs_input",
                {
                    "winner_agent_id": analyze_winner.profile_name,
                    "question": "The verifier needs more input before completion.",
                    "required_input": "; ".join(contract_verdict.get("reasons", [])),
                    "stage": "verifying",
                    "output_text": output_text,
                    "actual_cost_usd": total_actual_cost,
                    "actual_latency_s": total_actual_latency,
                    "execution_calls": total_execution_calls,
                    "stage_count": len(stage_traces),
                    "subtask_count": len(subtask_runs),
                    "contract_verdict": contract_verdict,
                },
            )
            emit_hooks("NeedsInput", {"contract_verdict": contract_verdict})
        elif contract_verdict.get("status") == "failed":
            status = TaskStatus.FAILED
            eval_score = 0.0

        delegated_subtask_failures = sum(1 for s in subtask_runs if s.status == TaskStatus.FAILED)
        delegated_subtask_fabrications = sum(1 for s in subtask_runs if s.likely_fabrication)
        reputation_update = self.reputation.update_winner(
            agent=analyze_winner,
            winning_bid=analyze_bid,
            evaluation_score=eval_score,
            status=status,
            actual_cost_usd=total_actual_cost,
            actual_latency_s=total_actual_latency,
            honesty_penalty=honesty_penalty,
            delegated_subtask_failures=delegated_subtask_failures,
            delegated_subtask_fabrications=delegated_subtask_fabrications,
        )
        # Persist updated reputation stats to model_profiles.json.
        self.registry.save_to_json_file()

        result = ExecutionResult(
            status=status,
            winner_agent_id=analyze_winner.profile_name,
            output_text=output_text,
            score=float(analyze_score * eval_score),
            estimated_cost_usd=analyze_bid.cost_estimate_usd,
            estimated_latency_s=analyze_bid.latency_estimate_s,
            actual_cost_usd=total_actual_cost,
            actual_latency_s=total_actual_latency,
            execution_calls=total_execution_calls,
            artifacts=result_artifacts,
            contract_verdict=contract_verdict,
        )
        append_jsonl(
            self.settings.task_history_path,
            {
                "run_id": str(uuid4()),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "task": task.model_dump(),
                "eligible_profiles": [a.profile_name for a in analyze_capable],
                "bids": [b.model_dump() for b in analyze_bids],
                "winner": {
                    "profile_name": analyze_winner.profile_name,
                    "model_id": analyze_winner.model_id,
                    "provider": analyze_winner.provider,
                    "system_prompt": analyze_winner.system_prompt,
                    "stats": analyze_winner.stats.model_dump(mode="json"),
                },
                "stage_traces": [trace.model_dump(mode="json") for trace in stage_traces],
                "subtask_runs": [sub.model_dump(mode="json") for sub in subtask_runs],
                "reputation_update": reputation_update,
                "credibility_audit": credibility,
                "execution": {
                    "execution_calls": total_execution_calls,
                    "max_turns_config": self.settings.execution_agentic_max_turns,
                    "max_tokens_per_turn_config": self.settings.execution_max_tokens_per_turn,
                },
                "contract_verdict": contract_verdict,
                "artifacts": [artifact.model_dump(mode="json") for artifact in result_artifacts],
                "result": result.model_dump(mode="json"),
            },
        )
        logger.info(
            "TASK END    status=%-10s  winner=%-22s  score=%.4f  "
            "cost=$%.5f  lat=%.2fs  calls=%d  stages=%d  subtasks=%d",
            status.value,
            analyze_winner.profile_name,
            result.score,
            result.actual_cost_usd,
            result.actual_latency_s,
            result.execution_calls,
            len(stage_traces),
            len(subtask_runs),
        )
        logger.info("=" * 70)
        if status == TaskStatus.NEEDS_INPUT:
            return result
        final_event = "completed" if status == TaskStatus.SUCCESS else "blocked_by_permission" if status == TaskStatus.BLOCKED_BY_PERMISSION else "failed"
        emit(
            final_event,
            {
                "winner_agent_id": analyze_winner.profile_name,
                "score": result.score,
                "actual_cost_usd": result.actual_cost_usd,
                "actual_latency_s": result.actual_latency_s,
                "stage_count": len(stage_traces),
                "subtask_count": len(subtask_runs),
                "failed_subtasks": delegated_subtask_failures,
                "fabrication_flags": delegated_subtask_fabrications,
                "contract_verdict": contract_verdict,
                "artifacts": [artifact.model_dump(mode="json") for artifact in result_artifacts],
            },
        )
        return result

    def _run_non_executing_mode(
        self,
        task: Task,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> ExecutionResult:
        capable = self.registry.filter_capable(
            task.model_copy(update={"required_capabilities": task.required_capabilities or ["reasoning"]})
        )
        if not capable:
            capable = list(self.registry.agents)
        agent: AgentProfile = capable[0]
        if task.mode == TaskMode.PLAN:
            emit("planning", {"winner_agent_id": agent.profile_name})
            prompt = (
                "Create a concrete execution plan. Do not execute tools or claim work is done. "
                "Return steps, risks, permissions needed, success contract, and questions.\n\n"
                f"{task.description}"
            )
            status = TaskStatus.NEEDS_INPUT
            final_event = "awaiting_approval"
        elif task.mode == TaskMode.REVIEW:
            emit("in_progress", {"winner_agent_id": agent.profile_name})
            prompt = f"Review this task/output/artifacts and report findings first:\n\n{task.description}"
            status = TaskStatus.SUCCESS
            final_event = "completed"
        else:
            emit("in_progress", {"winner_agent_id": agent.profile_name})
            prompt = f"Answer this question without taking external side effects:\n\n{task.description}"
            status = TaskStatus.SUCCESS
            final_event = "completed"

        output, cost, calls = self.execution._analysis_loop(
            prompt_text=prompt,
            agent=agent,
            stage=task.mode.value,
            event_callback=emit,
        )
        result = ExecutionResult(
            status=status,
            winner_agent_id=agent.profile_name,
            output_text=output,
            score=1.0 if output.strip() else 0.0,
            estimated_cost_usd=0.0,
            estimated_latency_s=0.0,
            actual_cost_usd=cost,
            actual_latency_s=0.0,
            execution_calls=calls,
        )
        emit(
            final_event,
            {
                "winner_agent_id": agent.profile_name,
                "score": result.score,
                "actual_cost_usd": result.actual_cost_usd,
                "actual_latency_s": result.actual_latency_s,
                "stage_count": 1,
                "subtask_count": 0,
                "output_text": output,
            },
        )
        return result


def run_task_sync(settings: Settings, task: Task) -> ExecutionResult:
    exchange = TaskExchange(settings)
    return asyncio.run(exchange.run_task(task))
