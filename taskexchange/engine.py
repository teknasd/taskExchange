"""TaskExchange orchestrator."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any, Callable
from uuid import uuid4

from taskexchange.bedrock import build_bedrock_client, validate_bedrock_config, verify_bedrock_model
from taskexchange.bidding import BiddingEngine
from taskexchange.config import Settings
from taskexchange.execution import BedrockExecutionEngine
from taskexchange.models import ExecutionResult, StageTrace, SubtaskResult, SubtaskSpec, Task, TaskStatus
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

        logger.info(
            "=" * 70,
        )
        logger.info(
            "TASK START  type=%-16s  caps=%s",
            task.task_type,
            task.required_capabilities,
        )
        logger.info("  desc=%s", task.description[:120])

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
                stage="retrieve", task=retrieval_task, agent=retrieval_winner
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

        # Hybrid branch: optional dynamic subtasks for approved task types.
        final_candidate = analysis_output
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
            TaskStatus.FAILED
            if not output_text.strip() or _is_not_possible(output_text)
            else TaskStatus.SUCCESS
        )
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
        emit(
            "completed" if status == TaskStatus.SUCCESS else "failed",
            {
                "winner_agent_id": analyze_winner.profile_name,
                "score": result.score,
                "actual_cost_usd": result.actual_cost_usd,
                "actual_latency_s": result.actual_latency_s,
                "stage_count": len(stage_traces),
                "subtask_count": len(subtask_runs),
                "failed_subtasks": delegated_subtask_failures,
                "fabrication_flags": delegated_subtask_fabrications,
            },
        )
        return result


def run_task_sync(settings: Settings, task: Task) -> ExecutionResult:
    exchange = TaskExchange(settings)
    return asyncio.run(exchange.run_task(task))
