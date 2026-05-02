"""Winner execution using Bedrock converse calls."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.error import URLError
from urllib.request import Request, urlopen

from taskexchange.models import AgentProfile, Task
from taskexchange.policy import PolicyViolation, require_page_limit, require_runtime, require_url_access, require_write_path

logger = logging.getLogger("taskexchange.execution")

ExecutionEventCallback = Callable[[str, dict[str, Any]], None]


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


def _page_title(raw: str, fallback: str) -> str:
    for pattern in (
        r"(?is)<h1[^>]*>(.*?)</h1>",
        r"(?is)<h2[^>]*>(.*?)</h2>",
        r"(?is)<title[^>]*>(.*?)</title>",
    ):
        match = re.search(pattern, raw)
        if match:
            title = _strip_html(match.group(1))
            if title:
                return unescape(title)
    return fallback


def _safe_filename(value: str, fallback: str = "page") -> str:
    value = unescape(value).strip() or fallback
    value = re.sub(r"[\\/*?:\"<>|]+", "", value)
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._")
    return (value or fallback)[:180]


def _extract_links(raw: str, base_url: str) -> list[str]:
    links: list[str] = []
    seen: set[str] = set()
    for href in re.findall(r'''(?is)<a\b[^>]*\bhref=["']([^"']+)["']''', raw):
        href = unescape(href).strip()
        if not href or href.startswith(("javascript:", "mailto:", "#")):
            continue
        url = urldefrag(urljoin(base_url, href))[0]
        if url not in seen:
            seen.add(url)
            links.append(url)
    return links


def _allowed_crawl_url(url: str, *, start_host: str, start_path: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.netloc != start_host:
        return False
    path = parsed.path or "/"
    if re.search(r"\.(css|js|png|jpg|jpeg|gif|svg|ico|pdf|zip)$", path, re.I):
        return False
    browse_root = start_path.rstrip("/")
    return path.startswith(browse_root) or path.startswith("/doc/")


def _write_download_page(
    *,
    out_dir: Path,
    url: str,
    raw_html: str,
    index: int,
) -> dict[str, Any]:
    title = _page_title(raw_html, f"page_{index:04d}")
    stem = f"{index:04d}_{_safe_filename(title)}"
    html_path = out_dir / "html" / f"{stem}.html"
    md_path = out_dir / "md" / f"{stem}.md"
    html_path.write_text(raw_html, encoding="utf-8", errors="ignore")
    text = _strip_html(raw_html)
    md_path.write_text(
        f"# {title}\n\nSource: {url}\n\n{text}\n",
        encoding="utf-8",
        errors="ignore",
    )
    return {
        "url": url,
        "title": title,
        "html_path": str(html_path),
        "md_path": str(md_path),
        "chars": len(text),
    }


def _safe_task_workspace_name(task: Task) -> str:
    value = task.task_id or _safe_filename(task.description[:80], "ad_hoc_task")
    return _safe_filename(value, "ad_hoc_task")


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

    def _analysis_loop(
        self,
        *,
        prompt_text: str,
        agent: AgentProfile,
        stage: str = "",
        event_callback: ExecutionEventCallback | None = None,
    ) -> tuple[str, float, int]:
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
                            "and improve it when asked in follow-up turns.\n\n"
                            "If you cannot proceed without more input from the user, stop and return "
                            'ONLY JSON: {"status":"needs_input","question":"...",'
                            '"required_input":"..."}'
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
            if event_callback:
                event_callback(
                    "turn_started",
                    {"stage": stage, "agent_id": agent.profile_name, "turn": turn, "max_turns": self.max_turns},
                )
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
            if event_callback:
                event_callback(
                    "turn_output",
                    {
                        "stage": stage,
                        "agent_id": agent.profile_name,
                        "turn": turn,
                        "content": output_text,
                        "cost_usd": turn_cost,
                        "latency_s": turn_latency,
                        "input_tokens": usage.get("inputTokens", 0),
                        "output_tokens": usage.get("outputTokens", 0),
                    },
                )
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

    def execute_retrieval(
        self,
        task: Task,
        agent: AgentProfile,
        *,
        event_callback: ExecutionEventCallback | None = None,
    ) -> tuple[str, float, float, int]:
        start = time.perf_counter()
        urls = list(task.source_urls or [])
        if not urls:
            urls = _extract_urls(task.description)
        fetched = []
        for url in urls:
            item = _fetch_url(url)
            fetched.append(item)
            if event_callback:
                event_callback(
                    "retrieval_result",
                    {
                        "stage": "retrieve",
                        "agent_id": agent.profile_name,
                        "url": item.get("url", url),
                        "status": item.get("status", "failed"),
                        "chars": item.get("chars", 0),
                        "error": item.get("error", ""),
                        "content": item.get("text_excerpt", "")[:2000],
                    },
                )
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
        event_callback: ExecutionEventCallback | None = None,
    ) -> tuple[str, float, float, int]:
        start = time.perf_counter()
        prompt_text = task.description
        if evidence_text.strip():
            prompt_text = (
                f"{task.description}\n\n"
                "Evidence from prior stages (treat as primary context):\n"
                f"{evidence_text}"
            )
        output, total_cost, calls = self._analysis_loop(
            prompt_text=prompt_text,
            agent=agent,
            stage="analyze",
            event_callback=event_callback,
        )
        latency = time.perf_counter() - start
        return output, total_cost, latency, calls

    def execute_verification(
        self,
        task: Task,
        agent: AgentProfile,
        *,
        candidate_output: str,
        evidence_text: str = "",
        event_callback: ExecutionEventCallback | None = None,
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
        output, total_cost, calls = self._analysis_loop(
            prompt_text=verify_prompt,
            agent=agent,
            stage="verify",
            event_callback=event_callback,
        )
        latency = time.perf_counter() - start
        return output, total_cost, latency, calls

    def execute_download(
        self,
        task: Task,
        agent: AgentProfile,
        *,
        event_callback: ExecutionEventCallback | None = None,
    ) -> tuple[str, float, float, int]:
        start = time.perf_counter()
        urls = list(task.source_urls or []) or _extract_urls(task.description)
        if not urls:
            output = json.dumps(
                {
                    "status": "needs_input",
                    "question": "Which URL should I crawl and download?",
                    "required_input": "Provide a starting URL.",
                },
                ensure_ascii=True,
            )
            return output, 0.0, time.perf_counter() - start, 0

        start_url = urls[0].rstrip(".,")
        parsed_start = urlparse(start_url)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        workspace_root = (
            Path(task.workspace_path)
            if task.workspace_path
            else Path(os.environ.get("TASKEXCHANGE_WORKSPACE_DIR", Path.cwd() / "workspaces"))
            / _safe_task_workspace_name(task)
        )
        downloads_root = workspace_root / "downloads"
        permissions = task.permissions.model_copy(update={"write_roots": [str(workspace_root)]})
        try:
            require_url_access(start_url, permissions)
        except PolicyViolation as exc:
            if event_callback:
                event_callback(
                    "permission_blocked",
                    {
                        "stage": "analyze",
                        "agent_id": agent.profile_name,
                        "content": str(exc),
                        "url": start_url,
                    },
                )
            output = json.dumps({"status": "blocked_by_permission", "reason": str(exc)}, ensure_ascii=True)
            return output, 0.0, time.perf_counter() - start, 0

        out_dir = downloads_root / f"{_safe_filename(parsed_start.netloc)}_{run_id}"
        try:
            require_write_path(out_dir, permissions)
        except PolicyViolation as exc:
            if event_callback:
                event_callback(
                    "permission_blocked",
                    {
                        "stage": "analyze",
                        "agent_id": agent.profile_name,
                        "content": str(exc),
                    },
                )
            output = json.dumps({"status": "blocked_by_permission", "reason": str(exc)}, ensure_ascii=True)
            return output, 0.0, time.perf_counter() - start, 0
        (out_dir / "html").mkdir(parents=True, exist_ok=True)
        (out_dir / "md").mkdir(parents=True, exist_ok=True)
        if event_callback:
            event_callback(
                "workspace_ready",
                {
                    "stage": "analyze",
                    "agent_id": agent.profile_name,
                    "workspace_path": str(workspace_root),
                    "downloads_path": str(downloads_root),
                    "content": f"Workspace ready: {workspace_root}",
                },
            )

        max_pages = int(os.environ.get("TASKEXCHANGE_DOWNLOAD_MAX_PAGES", str(permissions.max_pages)))
        queue: list[tuple[str, int]] = [(start_url, 0)]
        queued = {start_url}
        visited: set[str] = set()
        saved: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        max_depth = permissions.max_depth

        while queue and len(visited) < max_pages:
            try:
                require_runtime(start, permissions)
                require_page_limit(len(visited) + 1, permissions)
            except PolicyViolation as exc:
                failures.append({"url": queue[0][0] if queue else "", "error": str(exc)})
                if event_callback:
                    event_callback(
                        "permission_blocked",
                        {
                            "stage": "analyze",
                            "agent_id": agent.profile_name,
                            "content": str(exc),
                        },
                    )
                break
            url, depth = queue.pop(0)
            if url in visited:
                continue
            try:
                require_url_access(url, permissions)
            except PolicyViolation as exc:
                failures.append({"url": url, "error": str(exc)})
                if event_callback:
                    event_callback(
                        "permission_blocked",
                        {
                            "stage": "analyze",
                            "agent_id": agent.profile_name,
                            "content": str(exc),
                            "url": url,
                        },
                    )
                continue
            visited.add(url)
            t0 = time.perf_counter()
            try:
                req = Request(url, headers={"User-Agent": "TaskExchange/0.1"})
                with urlopen(req, timeout=25.0) as resp:
                    raw = resp.read().decode("utf-8", errors="ignore")
                page = _write_download_page(out_dir=out_dir, url=url, raw_html=raw, index=len(saved) + 1)
                saved.append(page)
                if event_callback:
                    event_callback(
                        "download_saved",
                        {
                            "stage": "analyze",
                            "agent_id": agent.profile_name,
                            "url": url,
                            "content": f"Saved {page['md_path']}",
                            "html_path": page["html_path"],
                            "md_path": page["md_path"],
                            "chars": page["chars"],
                            "latency_s": time.perf_counter() - t0,
                        },
                    )
                if depth < max_depth:
                    for link in _extract_links(raw, url):
                        if link in queued or link in visited:
                            continue
                        if _allowed_crawl_url(
                            link,
                            start_host=parsed_start.netloc,
                            start_path=parsed_start.path or "/",
                        ) and task.permissions.network:
                            queued.add(link)
                            queue.append((link, depth + 1))
            except Exception as exc:  # noqa: BLE001
                failures.append({"url": url, "error": str(exc)})
                if event_callback:
                    event_callback(
                        "download_failed",
                        {
                            "stage": "analyze",
                            "agent_id": agent.profile_name,
                            "url": url,
                            "content": f"Failed to download {url}: {exc}",
                            "error": str(exc),
                        },
                    )

        manifest = {
            "status": "success" if saved else "failed",
            "start_url": start_url,
            "workspace_path": str(workspace_root),
            "output_dir": str(out_dir),
            "saved_count": len(saved),
            "failure_count": len(failures),
            "max_pages": max_pages,
            "saved_files": saved,
            "failures": failures[:50],
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if event_callback:
            event_callback(
                "artifact_created",
                {
                    "stage": "analyze",
                    "agent_id": agent.profile_name,
                    "artifact_type": "manifest",
                    "path": str(manifest_path),
                    "label": "manifest.json",
                    "size_bytes": manifest_path.stat().st_size if manifest_path.exists() else 0,
                    "content": f"Artifact created: {manifest_path}",
                    "metadata": {
                        "workspace_path": str(workspace_root),
                        "saved_count": len(saved),
                        "failure_count": len(failures),
                        "output_dir": str(out_dir),
                    },
                },
            )
        output = (
            f"Downloaded {len(saved)} page(s) from {start_url}.\n\n"
            f"Workspace: {workspace_root}\n"
            f"Output directory: {out_dir}\n"
            f"Manifest: {manifest_path}\n"
            f"HTML files: {out_dir / 'html'}\n"
            f"Markdown files: {out_dir / 'md'}\n\n"
            f"Failures: {len(failures)}"
        )
        return output, 0.0, time.perf_counter() - start, max(1, len(visited))

    def execute_stage(
        self,
        *,
        stage: str,
        task: Task,
        agent: AgentProfile,
        evidence_text: str = "",
        candidate_output: str = "",
        event_callback: ExecutionEventCallback | None = None,
    ) -> tuple[str, float, float, int]:
        if stage == "analyze" and "web-download" in set(agent.specs.capabilities):
            return self.execute_download(task, agent, event_callback=event_callback)
        if stage == "retrieve":
            return self.execute_retrieval(task, agent, event_callback=event_callback)
        if stage == "analyze":
            return self.execute_analysis(task, agent, evidence_text=evidence_text, event_callback=event_callback)
        if stage == "verify":
            return self.execute_verification(
                task,
                agent,
                candidate_output=candidate_output,
                evidence_text=evidence_text,
                event_callback=event_callback,
            )
        raise ValueError(f"Unsupported execution stage: {stage}")

    def execute(self, task: Task, agent: AgentProfile) -> tuple[str, float, float, int]:
        """Backward-compatible default execution entrypoint."""
        if "web-retrieval" in set(agent.specs.capabilities):
            return self.execute_retrieval(task, agent)
        return self.execute_analysis(task, agent)
