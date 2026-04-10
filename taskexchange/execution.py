"""Winner execution using Bedrock converse calls."""

from __future__ import annotations

import json
import logging
import re
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from taskexchange.models import AgentProfile, Task

logger = logging.getLogger("taskexchange.execution")


def _target_model(agent: AgentProfile) -> str:
    # POC uses one shared Bedrock connection/model across all profiles.
    return agent.model_id or agent.inference_profile_arn


def _extract_text_from_converse_response(response: dict) -> str:
    blocks = response.get("output", {}).get("message", {}).get("content", [])
    return " ".join(b.get("text", "") for b in blocks if isinstance(b, dict)).strip()


def _compute_cost_usd(response: dict, agent: AgentProfile) -> float:
    usage = response.get("usage", {}) or {}
    in_tokens = float(usage.get("inputTokens", 0) or 0)
    out_tokens = float(usage.get("outputTokens", 0) or 0)

    in_cost = (in_tokens / 1_000_000.0) * agent.specs.cost_per_1m_input_tokens
    out_cost = (out_tokens / 1_000_000.0) * agent.specs.cost_per_1m_output_tokens
    return in_cost + out_cost


def _extract_urls(text: str) -> list[str]:
    return re.findall(r"https?://[^\s)>\"]+", text)


def _strip_html(raw: str) -> str:
    text = re.sub(r"(?is)<script.*?>.*?</script>", " ", raw)
    text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _fetch_url(url: str, timeout_s: float = 25.0) -> dict:
    result: dict = {"url": url, "status": "failed", "chars": 0, "text_excerpt": "", "error": ""}
    logger.info("  FETCH  %s", url[:100])
    try:
        req = Request(url, headers={"User-Agent": "TaskExchange/0.1"})
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        text = _strip_html(raw)
        result["status"] = "ok"
        result["chars"] = len(text)
        result["text_excerpt"] = text[:12000]
        logger.info("  FETCH  OK  chars=%d  url=%s", len(text), url[:80])
        return result
    except URLError as exc:
        result["error"] = str(exc)
        logger.warning("  FETCH  FAIL  url=%s  error=%s", url[:80], exc)
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        logger.warning("  FETCH  FAIL  url=%s  error=%s", url[:80], exc)
        return result


class BedrockExecutionEngine:
    def __init__(
        self,
        bedrock_client,
        *,
        max_turns: int = 4,
        max_tokens_per_turn: int = 900,
    ) -> None:
        self.bedrock_client = bedrock_client
        self.max_turns = max(1, max_turns)
        self.max_tokens_per_turn = max(200, max_tokens_per_turn)

    def _analysis_loop(self, *, prompt_text: str, agent: AgentProfile) -> tuple[str, float, int]:
        logger.info(
            "EXEC     agent=%-22s  max_turns=%d  max_tokens=%d",
            agent.profile_name,
            self.max_turns,
            self.max_tokens_per_turn,
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "text": (
                            f"{prompt_text}\n\n"
                            "Work in iterative mode: produce your best answer, then self-critique "
                            "and improve it when asked in follow-up turns."
                        )
                    }
                ],
            }
        ]
        total_cost = 0.0
        execution_calls = 0
        best_output = ""
        previous_output = ""

        for turn in range(1, self.max_turns + 1):
            t0 = time.perf_counter()
            response = self.bedrock_client.converse(
                modelId=_target_model(agent),
                system=[{"text": agent.system_prompt}] if agent.system_prompt else [],
                messages=messages,
                inferenceConfig={"maxTokens": self.max_tokens_per_turn, "temperature": 0.1},
            )
            turn_latency = time.perf_counter() - t0
            execution_calls += 1
            output_text = _extract_text_from_converse_response(response)
            turn_cost = _compute_cost_usd(response, agent)
            total_cost += turn_cost
            best_output = output_text

            usage = response.get("usage", {}) or {}
            logger.info(
                "  TURN   %d/%d  in=%d out=%d  cost=$%.5f  lat=%.2fs",
                turn,
                self.max_turns,
                usage.get("inputTokens", 0),
                usage.get("outputTokens", 0),
                turn_cost,
                turn_latency,
            )

            # Stop if output converged (no meaningful change) after at least 2 turns.
            if turn > 1 and output_text.strip() == previous_output.strip():
                logger.info("  TURN   converged at turn %d — stopping early", turn)
                break

            previous_output = output_text
            if turn == self.max_turns:
                break

            messages.append({"role": "assistant", "content": [{"text": output_text}]})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "text": (
                                "Critique your previous answer for factual accuracy, completeness, and "
                                "format compliance. Return an improved final answer only."
                            )
                        }
                    ],
                }
            )

        logger.info(
            "  EXEC   done  calls=%d  total_cost=$%.5f",
            execution_calls,
            total_cost,
        )
        return best_output, total_cost, execution_calls

    def execute_retrieval(self, task: Task, agent: AgentProfile) -> tuple[str, float, float, int]:
        start = time.perf_counter()
        urls = list(task.source_urls or [])
        if not urls:
            urls = _extract_urls(task.description)
        fetched = [_fetch_url(url) for url in urls]
        output = json.dumps(
            {
                "status": "ok" if any(item["status"] == "ok" for item in fetched) else "failed",
                "fetched_sources": fetched,
            },
            ensure_ascii=True,
        )
        latency = time.perf_counter() - start
        return output, 0.0, latency, 1

    def execute_analysis(
        self,
        task: Task,
        agent: AgentProfile,
        *,
        evidence_text: str = "",
    ) -> tuple[str, float, float, int]:
        start = time.perf_counter()
        prompt_text = task.description
        if evidence_text.strip():
            prompt_text = (
                f"{task.description}\n\n"
                "Evidence from prior stages (treat as primary context):\n"
                f"{evidence_text}"
            )
        output, total_cost, calls = self._analysis_loop(prompt_text=prompt_text, agent=agent)
        latency = time.perf_counter() - start
        return output, total_cost, latency, calls

    def execute_verification(
        self,
        task: Task,
        agent: AgentProfile,
        *,
        candidate_output: str,
        evidence_text: str = "",
    ) -> tuple[str, float, float, int]:
        start = time.perf_counter()
        verify_prompt = (
            f"Task:\n{task.description}\n\n"
            "Candidate answer to verify:\n"
            f"{candidate_output}\n\n"
            "Check for factual consistency, format compliance, and obvious errors. "
            "Return strict JSON with keys: verdict (pass|fail), issues (array), improved_answer."
        )
        if evidence_text.strip():
            verify_prompt += f"\n\nEvidence:\n{evidence_text}"
        output, total_cost, calls = self._analysis_loop(prompt_text=verify_prompt, agent=agent)
        latency = time.perf_counter() - start
        return output, total_cost, latency, calls

    def execute_stage(
        self,
        *,
        stage: str,
        task: Task,
        agent: AgentProfile,
        evidence_text: str = "",
        candidate_output: str = "",
    ) -> tuple[str, float, float, int]:
        if stage == "retrieve":
            return self.execute_retrieval(task, agent)
        if stage == "analyze":
            return self.execute_analysis(task, agent, evidence_text=evidence_text)
        if stage == "verify":
            return self.execute_verification(
                task,
                agent,
                candidate_output=candidate_output,
                evidence_text=evidence_text,
            )
        raise ValueError(f"Unsupported execution stage: {stage}")

    def execute(self, task: Task, agent: AgentProfile) -> tuple[str, float, float, int]:
        """Backward-compatible default execution entrypoint."""
        if "web-retrieval" in set(agent.specs.capabilities):
            return self.execute_retrieval(task, agent)
        return self.execute_analysis(task, agent)
