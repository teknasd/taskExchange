"""Bid generation using real Bedrock converse calls."""

from __future__ import annotations

import asyncio
import json
import logging
import re

from taskexchange.models import AgentProfile, Bid, Task

logger = logging.getLogger("taskexchange.bidding")


def _extract_text_from_converse_response(response: dict) -> str:
    blocks = response.get("output", {}).get("message", {}).get("content", [])
    return " ".join(b.get("text", "") for b in blocks if isinstance(b, dict)).strip()


def _extract_json(text: str) -> dict:
    # Best-effort extraction in case model wraps JSON in prose/fences.
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    payload = match.group(0) if match else text
    return json.loads(payload)


def _bid_prompt(task: Task) -> str:
    return (
        "You are evaluating whether you should take on a task.\n\n"
        f"Task summary: {task.description}\n"
        f"Task type: {task.task_type}\n"
        f"Required capabilities: {task.required_capabilities}\n"
        "Constraints: "
        f"budget=${task.constraints.max_budget}, "
        f"max_latency={task.constraints.max_latency}s\n\n"
        "Assess your own suitability. Respond ONLY with a JSON object:\n"
        "{\n"
        '  "confidence": <0.0-1.0>,\n'
        '  "cost_estimate_usd": <estimated cost in USD>,\n'
        '  "latency_estimate_s": <estimated seconds>,\n'
        '  "reasoning": "<one sentence>"\n'
        "}"
    )


def _target_model(agent: AgentProfile) -> str:
    # POC uses one shared Bedrock connection/model across all profiles.
    return agent.model_id or agent.inference_profile_arn


def _is_download_task(task: Task) -> bool:
    text = f"{task.task_type} {task.description}".lower()
    return bool(
        re.search(r"https?://", text)
        and any(word in text for word in ("download", "crawl", "scrape", "save", "html", "markdown", ".md"))
    )


class BiddingEngine:
    def __init__(self, bedrock_client) -> None:
        self.bedrock_client = bedrock_client

    def _single_bid(self, task: Task, agent: AgentProfile) -> Bid:
        if "web-download" in set(agent.specs.capabilities):
            if _is_download_task(task):
                bid = Bid(
                    agent_id=agent.profile_name,
                    confidence=0.99,
                    cost_estimate_usd=0.0,
                    latency_estimate_s=min(max(agent.specs.avg_latency_s, 1.0), task.constraints.max_latency),
                    reasoning="I can crawl linked web pages and write fetched content to local HTML/Markdown files.",
                    raw_text="heuristic_web_download_bid",
                )
                logger.info(
                    "  BID  %-22s  conf=%.2f  est=$%.4f  lat=%.1fs  | %s",
                    agent.profile_name,
                    bid.confidence,
                    bid.cost_estimate_usd,
                    bid.latency_estimate_s,
                    bid.reasoning[:80],
                )
                return bid
            return self._fallback_bid(agent, "web-download profile only bids on URL download/crawl tasks")

        response = self.bedrock_client.converse(
            modelId=_target_model(agent),
            system=[{"text": agent.system_prompt}] if agent.system_prompt else [],
            messages=[{"role": "user", "content": [{"text": _bid_prompt(task)}]}],
            inferenceConfig={"maxTokens": 150, "temperature": 0.1},
        )
        text = _extract_text_from_converse_response(response)
        payload = _extract_json(text)

        bid = Bid(
            agent_id=agent.profile_name,
            confidence=float(payload.get("confidence", 0.0)),
            cost_estimate_usd=max(float(payload.get("cost_estimate_usd", 0.0)), 0.0),
            latency_estimate_s=max(float(payload.get("latency_estimate_s", 9999.0)), 0.0),
            reasoning=str(payload.get("reasoning", "")),
            raw_text=text,
        )
        logger.info(
            "  BID  %-22s  conf=%.2f  est=$%.4f  lat=%.1fs  | %s",
            agent.profile_name,
            bid.confidence,
            bid.cost_estimate_usd,
            bid.latency_estimate_s,
            bid.reasoning[:80],
        )
        return bid

    @staticmethod
    def _fallback_bid(agent: AgentProfile, reason: str) -> Bid:
        # Conservative heuristic bid keeps POC alive when model bid calls fail.
        bid = Bid(
            agent_id=agent.profile_name,
            confidence=max(min(agent.stats.success_rate, 0.75), 0.2),
            cost_estimate_usd=0.01,
            latency_estimate_s=max(agent.specs.avg_latency_s, 0.5),
            reasoning=f"fallback_bid: {reason}",
            raw_text="",
        )
        logger.warning(
            "  BID  %-22s  FALLBACK  conf=%.2f  | %s",
            agent.profile_name,
            bid.confidence,
            reason[:100],
        )
        return bid

    async def run_bid_round(self, task: Task, agents: list[AgentProfile]) -> list[Bid]:
        logger.info(
            "AUCTION  type=%-16s  %d agent(s) bidding",
            task.task_type,
            len(agents),
        )

        async def run_one(agent: AgentProfile) -> Bid:
            try:
                return await asyncio.to_thread(self._single_bid, task, agent)
            except Exception as exc:
                return self._fallback_bid(agent, str(exc))

        bids = await asyncio.gather(*(run_one(agent) for agent in agents))
        return bids
