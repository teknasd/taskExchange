"""Core domain models for TaskExchange POC."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TaskConstraints(BaseModel):
    max_budget: float = Field(default=1.0, ge=0.0)
    max_latency: float = Field(default=30.0, ge=0.0)
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class Task(BaseModel):
    description: str
    task_type: str
    required_capabilities: list[str] = Field(default_factory=list)
    constraints: TaskConstraints = Field(default_factory=TaskConstraints)
    evaluation: dict[str, Any] = Field(default_factory=dict)
    source_urls: list[str] = Field(default_factory=list)
    require_source_fetch: bool = False
    orchestrate_subtasks: bool = False
    allowed_dynamic_subtask_types: list[str] = Field(default_factory=lambda: ["reasoning", "research"])
    max_subtask_depth: int = Field(default=2, ge=0)
    max_subtasks: int = Field(default=5, ge=0)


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
    model_id: str
    inference_profile_arn: str = ""
    provider: str = "anthropic"
    system_prompt: str = ""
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
