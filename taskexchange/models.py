"""Core domain models for TaskExchange POC."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TaskConstraints(BaseModel):
    max_budget: float = Field(default=1.0, ge=0.0)
    max_latency: float = Field(default=30.0, ge=0.0)
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class TaskMode(str, Enum):
    ASK = "ask"
    PLAN = "plan"
    AGENT = "agent"
    REVIEW = "review"
    TOOL = "tool"


class RuntimeState(str, Enum):
    QUEUED = "queued"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    AUCTIONING = "auctioning"
    RUNNING = "running"
    IN_PROGRESS = "in_progress"
    SUBTASKING = "subtasking"
    NEEDS_INPUT = "needs_input"
    BLOCKED_BY_PERMISSION = "blocked_by_permission"
    VERIFYING = "verifying"
    REPAIRING = "repairing"
    CANCELLED = "cancelled"
    ARCHIVED = "archived"
    COMPLETED = "completed"
    FAILED = "failed"


class PermissionEnvelope(BaseModel):
    network: bool = True
    allowed_domains: list[str] = Field(default_factory=list)
    write_roots: list[str] = Field(default_factory=lambda: ["downloads"])
    max_pages: int = Field(default=500, ge=1)
    max_depth: int = Field(default=4, ge=0)
    max_runtime_s: float = Field(default=600.0, ge=0.0)
    approval_policy: str = "on_request"


class SuccessContract(BaseModel):
    requires_artifacts: bool = False
    manifest_required: bool = False
    min_files: int = Field(default=0, ge=0)
    allowed_extensions: list[str] = Field(default_factory=list)
    verify_paths_exist: bool = True
    min_text_chars_per_file: int = Field(default=0, ge=0)


class Artifact(BaseModel):
    artifact_type: str
    path: str
    label: str = ""
    size_bytes: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Task(BaseModel):
    task_id: str = ""
    workspace_path: str = ""
    description: str
    task_type: str
    mode: TaskMode = TaskMode.AGENT
    required_capabilities: list[str] = Field(default_factory=list)
    constraints: TaskConstraints = Field(default_factory=TaskConstraints)
    evaluation: dict[str, Any] = Field(default_factory=dict)
    permissions: PermissionEnvelope = Field(default_factory=PermissionEnvelope)
    success_contract: SuccessContract = Field(default_factory=SuccessContract)
    artifacts: list[Artifact] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)
    require_source_fetch: bool = False
    orchestrate_subtasks: bool = False
    allowed_dynamic_subtask_types: list[str] = Field(default_factory=lambda: ["reasoning", "research"])
    max_subtask_depth: int = Field(default=2, ge=0)
    max_subtasks: int = Field(default=5, ge=0)
    parent_task_id: str = ""
    root_task_id: str = ""
    depth: int = Field(default=0, ge=0)
    subtask_role: str = ""


class AgentSpecs(BaseModel):
    cost_per_1m_input_tokens: float = Field(default=3.0, ge=0.0)
    cost_per_1m_output_tokens: float = Field(default=15.0, ge=0.0)
    avg_latency_s: float = Field(default=3.0, ge=0.0)
    capabilities: list[str] = Field(default_factory=list)


class AgentStats(BaseModel):
    reputation: float = Field(default=0.5, ge=0.0)
    success_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    cost_accuracy: float = Field(default=0.5, ge=0.0, le=1.0)
    latency_accuracy: float = Field(default=0.5, ge=0.0, le=1.0)
    task_count: int = Field(default=0, ge=0)


class AgentProfile(BaseModel):
    profile_name: str
    description: str = ""
    kind: str = "llm"
    executor: str = ""
    model_id: str
    inference_profile_arn: str = ""
    provider: str = "anthropic"
    system_prompt: str = ""
    permissions_required: list[str] = Field(default_factory=list)
    success_contract_defaults: dict[str, Any] = Field(default_factory=dict)
    specs: AgentSpecs = Field(default_factory=AgentSpecs)
    stats: AgentStats = Field(default_factory=AgentStats)


class Bid(BaseModel):
    agent_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    cost_estimate_usd: float = Field(ge=0.0)
    latency_estimate_s: float = Field(ge=0.0)
    reasoning: str = ""
    raw_text: str = ""


class SubtaskSpec(BaseModel):
    subtask_id: str
    task_type: str
    description: str
    required_capabilities: list[str] = Field(default_factory=list)
    parent_stage: str = ""
    depth: int = 0


class SubtaskResult(BaseModel):
    subtask_id: str
    task_type: str
    winner_agent_id: str
    status: TaskStatus
    score: float
    output_text: str
    actual_cost_usd: float
    actual_latency_s: float
    execution_calls: int = 1
    likely_fabrication: bool = False


class StageTrace(BaseModel):
    stage: str
    winner_agent_id: str = ""
    status: str = "pending"
    score: float = 0.0
    estimated_cost_usd: float = 0.0
    estimated_latency_s: float = 0.0
    actual_cost_usd: float = 0.0
    actual_latency_s: float = 0.0
    execution_calls: int = 0
    notes: str = ""


class TaskStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    NEEDS_INPUT = "needs_input"
    BLOCKED_BY_PERMISSION = "blocked_by_permission"


class ExecutionResult(BaseModel):
    status: TaskStatus
    winner_agent_id: str
    output_text: str
    score: float
    estimated_cost_usd: float
    estimated_latency_s: float
    actual_cost_usd: float
    actual_latency_s: float
    execution_calls: int = 1
    artifacts: list[Artifact] = Field(default_factory=list)
    contract_verdict: dict[str, Any] = Field(default_factory=dict)
