# TaskExchange: Market-Based AI Agent Allocation

## What This Builds

A Python engine where:

1. A Task is submitted with constraints (budget, latency, quality, required capabilities)
2. A task summary is generated and sent to all capable agents
3. Each agent makes a **real LLM bid call** — reading the task summary and self-assessing confidence, cost, and latency
4. A ScoringEngine selects the best agent using `score = (confidence × reputation) / (cost + w × latency)`
5. The winning agent executes the **full task** via AWS Bedrock
6. An Evaluator scores the output
7. The ReputationSystem updates the winning agent's stats (including bid accuracy)

---

## Full System Flow

```mermaid
flowchart TD
    User["User / CLI"] -->|"submit(task)"| TE["TaskExchange (engine.py)"]
    TE -->|"generate summary"| TS["Task Summary"]
    TS --> AR["AgentRegistry (registry.py)"]
    AR -->|"all registered agents"| PF["Capability Pre-Filter\nNO LLM call\nprofile tags only"]
    PF -->|"disqualified"| DROP["Dropped (no cost incurred)"]
    PF -->|"capable agents only"| BE["BiddingEngine (bidding.py)"]
    BE -->|"task summary + bid prompt"| B1["Model A bid call"]
    BE -->|"task summary + bid prompt"| B2["Model B bid call"]
    BE -->|"task summary + bid prompt"| B3["Model C...N bid call"]
    B1 -->|"confidence, cost, latency"| SC["ScoringEngine (scoring.py)"]
    B2 --> SC
    B3 --> SC
    SC -->|"hard constraint filter then score"| WIN["Winner Selected"]
    WIN --> EX["ExecutionEngine (execution.py)"]
    EX -->|"full task prompt"| BR["AWS Bedrock"]
    BR -->|"output"| EV["EvaluationLayer (evaluation.py)"]
    EV -->|"outcome score"| RS["ReputationSystem (reputation.py)"]
    RS -->|"update stats + bid accuracy"| ST["Storage (storage.py)"]
    EV --> User
```

---

## Critical Design Decisions

### Scoring Formula

```
score = (confidence × reputation) / (cost_estimate + latency_weight × latency_estimate)
```

- `latency_weight` is a per-task-type tunable (default: 0.1, assumes 1s ≈ $0.10 cost equivalent)
- Guard: denominator floored at `1e-6` to prevent division by zero
- All bids are filtered against hard constraints first (max_budget, max_latency, min_confidence) — only remaining bids enter scoring

---

### Agent Profile Schema

Profiles are loaded directly from `BedRockInferenceProfiles.csv` (or equivalent JSON files in `profiles/`). The CSV columns map directly to the profile schema. Pydantic uses `model_config = ConfigDict(extra='allow')` so any extra fields from the CSV are preserved.

**Fields sourced directly from `BedRockInferenceProfiles.csv`:**

- `profile_name` — e.g. `"cop-3-7-sonnet"` (unique identifier used as agent_id)
- `model_id` — e.g. `"anthropic.claude-3-7-sonnet-20250219-v1:0"` (used for provider detection)
- `model_arn` — foundation model or inference profile ARN (may be empty for some models)
- `inference_profile_arn` — application inference profile ARN — **primary invocation target**
- `app` — which application this profile belongs to (used as a tag/capability hint)

**Defaulted fields (set at load time if absent):**

- `specs.cost_per_1k_input_tokens`, `specs.cost_per_1k_output_tokens`, `specs.avg_latency_s`
- `specs.capabilities` — list of strings (e.g. `["code", "reasoning", "extraction"]`) — can be set per profile or derived from app tag
- `stats.reputation` — defaults to `0.5` (neutral prior)
- `stats.success_rate`, `stats.cost_accuracy`, `stats.latency_accuracy`
- `provider` — auto-detected from `model_id` prefix (see provider table in Execution section)

---

### Bid Generation (Real LLM Calls)

Each capable agent makes a **real LLM call** to self-assess the task. A compact task summary is constructed once and sent to all agents in parallel.

**Bid prompt sent to each model:**

```
You are evaluating whether you should take on a task.

Task summary: {task_summary}
Task type: {task_type}
Required capabilities: {required_capabilities}
Constraints: budget=${max_budget}, max_latency={max_latency}s

Assess your own suitability. Respond ONLY with a JSON object:
{
  "confidence": <0.0-1.0, your probability of completing this successfully>,
  "cost_estimate_usd": <your estimated cost for this task in USD>,
  "latency_estimate_s": <your estimated execution time in seconds>,
  "reasoning": "<one sentence explaining your assessment>"
}
```

**Step 1 — Capability Pre-Filter (zero cost, no LLM call):**

Before any API call is made, `AgentRegistry.filter_capable(task)` runs a pure profile-tag match:

```python
qualified = [
    agent for agent in registry.agents
    if set(task.required_capabilities).issubset(set(agent.specs.capabilities))
]
```

Agents that don't qualify are dropped immediately — zero cost, zero latency. Only the passing set proceeds to the bid round.

**Step 2 — Bid calls (concurrent, real LLM):**

- Each qualified agent receives the task summary + bid prompt
- All bid calls run concurrently via `asyncio.gather`
- Each profile can optionally specify a `bidding_model_arn` — a cheaper variant to use for bidding (e.g., Haiku bids on behalf of Sonnet); if absent, the model bids using itself
- Bid prompt is intentionally minimal (short input, ~100 token structured JSON response)

**Why self-assessed bids are better than profile heuristics:**

- Self-assessed confidence is more calibrated — the model knows what it doesn't know
- A model encountering an unfamiliar task format will return low confidence vs a profile always returning its average success rate
- Bid accuracy tracking becomes meaningful: if a model bids 0.9 confidence and fails, reputation decays harder than if it bid 0.4

---

### Execution (AWS Bedrock)

**Use `langchain_aws.ChatBedrockConverse` — not raw `invoke_model`.**

This is the established pattern in `automagic/service/agent/bedrock.py` and is model-agnostic.
The Bedrock Converse API handles all model families (Anthropic, Meta, Amazon, Mistral, OpenAI, DeepSeek, Qwen) with one unified interface.
No per-family request formatters needed.

**Client setup (mirrored from `automagic/service/agent/bedrock.py`):**

```python
boto_config = Config(
    retries={"max_attempts": 3},
    connect_timeout=5,
    read_timeout=150,
    max_pool_connections=50,
)

# If ROLE_ARN is set: assume role via STS, then create client with temp creds
# Otherwise: use ambient credentials (instance profile / env vars)
raw_client = boto3.client("bedrock-runtime", region_name=region, config=boto_config)
llm = ChatBedrockConverse(model=model_id, region_name=region, temperature=0.1, config=boto_config)

# When model_id is an ARN, provider must be set explicitly
if model_id.startswith("arn:"):
    llm = ChatBedrockConverse(..., provider=provider)
```

**Provider auto-detection from model_id prefix:**

| model_id prefix | provider |
|---|---|
| `anthropic.*` | `"anthropic"` |
| `meta.*` / `us.meta.*` | `"meta"` |
| `amazon.*` | `"amazon"` |
| `mistral.*` | `"mistral"` |
| `openai.*` | `"openai"` |
| `deepseek.*` | `"deepseek"` |
| `qwen.*` | `"qwen"` |

**Startup health check (from `verify_bedrock_model`):**

```python
response = bedrock_client.converse(
    modelId=model_id,
    messages=[{"role": "user", "content": [{"text": "Reply with exactly: pong"}]}],
    inferenceConfig={"maxTokens": 16, "temperature": 0.0},
)
```

**Profile ARN strategy (from `BedRockInferenceProfiles.csv`):**

Each profile in the CSV has both a `Model ARN` and an `Inference Profile ARN` (application inference profile). The `Inference Profile ARN` is what gets used for invocation — it handles billing attribution per application. The profile JSON schema therefore uses:

- `inference_profile_arn` — primary invocation target (always present in CSV)
- `model_id` — base model identifier (for provider detection + display)
- `model_arn` — optional, only present for some models

**For bid calls specifically** — use the raw `bedrock_client.converse()` with `maxTokens: 150` so bid calls are cheap and fast. The full `ChatBedrockConverse` LangChain wrapper is used for execution calls.

- Actual cost tracked from `response["usage"]` (`inputTokens`, `outputTokens` × cost_per_token from profile)
- Actual latency tracked with `time.perf_counter()`

---

### Reputation Update (EMA)

```python
accuracy_score = 1 - abs(estimated_cost - actual_cost) / (actual_cost + 1e-6)
outcome_score = evaluation_score * accuracy_score
new_reputation = alpha * outcome_score + (1 - alpha) * old_reputation  # alpha = 0.1
```

- Cold start: new agents get `reputation = 0.5`, first 5 tasks get a `+0.05` exploration bonus
- Reputation is persisted back to the profile's JSON file

---

### Evaluation (MVP, pluggable)

- `SchemaEvaluator` — checks output matches expected JSON schema
- `KeywordEvaluator` — checks presence of required terms
- `LLMJudgeEvaluator` — optional, routes to a cheap judge model (e.g. Haiku) — NOT default
- Default fallback: score = 0.7 if output is non-empty, 0.0 if empty

---

## Key Problems & Mitigations

- **Winner's curse** (most overconfident agent wins, fails, gets penalized): Addressed by `cost_accuracy` tracking — persistent over-bidders see reputation decay faster than their win rate increases
- **Cold start**: `reputation = 0.5` + exploration bonus for first 5 tasks
- **Bid gaming**: Penalty is proportional to bid inaccuracy, not just binary success/fail
- **Evaluation blindspot**: Open-ended tasks default to non-zero score if output exists; pluggable evaluators handle verifiable tasks properly
- **Bedrock request format divergence**: ARN prefix routing in `execution.py` handles per-family formats cleanly
- **Bid round cost**: Capability pre-filter (free, profile tags) gates access before any LLM call is made; `bidding_model_arn` lets heavy models use a cheap proxy to bid

---

## File Structure

```
taskexchange/
  __init__.py
  models.py          # Task, Bid, AgentProfile, ExecutionResult, TaskStatus
  bedrock.py         # Bedrock layer — assume_role(), create_bedrock_client(),
                     #   verify_bedrock_model(), build_chat_model(), provider auto-detection
                     #   (mirrored from automagic/service/agent/bedrock.py)
  registry.py        # AgentRegistry — loads from CSV or profiles/, capability filter
  scoring.py         # score_bid(), select_winner(), latency_weight logic
  bidding.py         # BiddingEngine — task summary, concurrent bid calls via raw converse()
  execution.py       # BedrockExecutionEngine — ChatBedrockConverse for full tasks,
                     #   actual cost from response["usage"], latency via perf_counter
  evaluation.py      # Evaluator base class, SchemaEvaluator, KeywordEvaluator, LLMJudgeEvaluator
  reputation.py      # ReputationUpdater — EMA update, cold start, persistence
  storage.py         # load CSV/JSON profiles, append task results to JSONL log
  engine.py          # TaskExchange — orchestrates the full lifecycle
  cli.py             # CLI: python -m taskexchange.cli run --task task.json

BedRockInferenceProfiles.csv   # source of truth for all agent profiles (already exists)

tasks/
  examples/
    code_task.json
    classification_task.json
    extraction_task.json

tests/
  test_scoring.py
  test_bidding.py
  test_reputation.py
  test_engine_mock.py

requirements.txt     # boto3, langchain-aws, pydantic, python-dotenv, pytest
.env.example         # AWS_REGION, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, ROLE_ARN
README.md
```

---

## Example Profile (from BedRockInferenceProfiles.csv — lightweight model)

```json
{
  "app": "MetaMapper",
  "profile_name": "meta-mapper-3-haiku",
  "model_id": "anthropic.claude-3-haiku-20240307-v1:0",
  "model_arn": "arn:aws:bedrock:us-east-1:038602670827:inference-profile/us.anthropic.claude-3-haiku-20240307-v1:0",
  "inference_profile_arn": "arn:aws:bedrock:us-east-1:038602670827:application-inference-profile/9wjb98igudvf",
  "provider": "anthropic",
  "specs": {
    "cost_per_1k_input_tokens": 0.00025,
    "cost_per_1k_output_tokens": 0.00125,
    "avg_latency_s": 1.2,
    "capabilities": ["classification", "extraction", "generation"]
  },
  "stats": {
    "reputation": 0.5
  }
}
```

## Example Profile (with bidding proxy — heavy model uses Haiku to bid)

```json
{
  "app": "COP",
  "profile_name": "cop-3-7-sonnet",
  "model_id": "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
  "model_arn": "arn:aws:bedrock:us-east-1:038602670827:inference-profile/us.anthropic.claude-3-7-sonnet-20250219-v1:0",
  "inference_profile_arn": "arn:aws:bedrock:us-east-1:038602670827:application-inference-profile/rbylw55w09ua",
  "bidding_inference_profile_arn": "arn:aws:bedrock:us-east-1:038602670827:application-inference-profile/9wjb98igudvf",
  "provider": "anthropic",
  "specs": {
    "cost_per_1k_input_tokens": 0.003,
    "cost_per_1k_output_tokens": 0.015,
    "avg_latency_s": 3.5,
    "capabilities": ["code", "reasoning", "classification", "extraction", "generation", "sql"]
  },
  "stats": {
    "reputation": 0.5
  }
}
```

## Profile Loading from CSV

`registry.py` can load profiles directly from the CSV:

```python
def load_profiles_from_csv(csv_path: Path) -> list[AgentProfile]:
    # reads BedRockInferenceProfiles.csv
    # maps columns: App→app, Profile Name→profile_name, Model ID→model_id,
    #               Model ARN→model_arn, Inference Profile ARN→inference_profile_arn
    # auto-detects provider from model_id prefix
    # fills default specs/stats
```

## Example Task

```json
{
  "description": "Extract all named entities from the following text: ...",
  "task_type": "extraction",
  "constraints": {
    "max_budget": 0.05,
    "max_latency": 5.0,
    "min_confidence": 0.7
  },
  "required_capabilities": ["extraction"],
  "evaluation": {
    "type": "schema",
    "schema": { "entities": ["array", "string"] }
  }
}
```

---

## Implementation Order

1. `models.py` — all Pydantic types first, everything else depends on these
2. `bedrock.py` — Bedrock layer (assume_role, client setup, verify, build_chat_model, provider detection) — mirror of `automagic/service/agent/bedrock.py` adapted for TaskExchange
3. `registry.py` — CSV loader (`load_profiles_from_csv`) + JSON profile loader + capability filter
4. `scoring.py` — pure scoring logic, no I/O
5. `bidding.py` — async bid round using raw `bedrock_client.converse()` with maxTokens=150
6. `execution.py` — full task execution using `ChatBedrockConverse`, cost/latency tracking
7. `evaluation.py` — pluggable evaluators
8. `reputation.py` — EMA update + persistence back to profile stats
9. `storage.py` — JSONL task history log
10. `engine.py` — orchestrator wiring all components
11. `cli.py` — CLI surface
12. `tasks/examples/` + `.env.example` — example data and config
13. `tests/` — unit tests for scoring, reputation, mock end-to-end
