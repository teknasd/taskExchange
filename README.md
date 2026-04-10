# TaskExchange

TaskExchange is a market-style orchestration engine for AI agents on AWS Bedrock.

Each task goes through:

1. **Auction** (eligible profiles bid on confidence/cost/latency)
2. **Execution** (winner runs in agentic multi-turn mode)
3. **Evaluation + Reputation** (score quality, update profile reputation)
4. **Storage** (full run trace saved to JSONL)

It also supports a **hybrid orchestration mode**:

- Fixed stages: `retrieve -> analyze -> verify`
- Optional dynamic subtasks for approved task types

---

## Why this project

- Route tasks to the best profile instead of one fixed model
- Keep decisions transparent (bids, winners, failures, stage traces)
- Penalize bad behavior (fabrication signals hurt reputation)
- Track real cost/latency and improve over time

---

## Project layout

```text
taskexchange/
  bedrock.py       # Bedrock client + role support
  config.py        # env loading
  models.py        # task/profile/bid/result models
  registry.py      # profile loader + capability filter
  bidding.py       # concurrent bid calls
  scoring.py       # winner selection + constraint checks
  execution.py     # retrieve/analyze/verify executors
  reputation.py    # reputation + honesty/delegation penalties
  storage.py       # JSONL persistence
  engine.py        # orchestration core
  cli.py           # CLI commands

tasks/examples/    # sample tasks
model_profiles.json
task_runs.jsonl
```

---

## Architecture

Diagram source files in this repo:
- `taskexchange-system-flow.drawio`
- `taskexchange-system-flow.png`

![TaskExchange System Flow](taskexchange-system-flow.png)

---

## Quick start

### 1) Install deps

```bash
pip install -r requirements.txt
```

### 2) Create env

```bash
cp .env.example .env
```

Fill required values in `.env`:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY` (or `AWS_SECRET_KEY`)
- `BEDROCK_MODEL_ID` (or `BEDROCK_INFERENCE_PROFILE_ARN`)
- optional `ROLE_ARN`

### 3) Health check

```bash
python -m taskexchange.cli health
```

---

## Run tasks

### Run one task

```bash
python -m taskexchange.cli run --task-file tasks/examples/extraction_task.json
```

### Run queue + task dashboard

```bash
python -m taskexchange.cli tasks --run-queue
```

### Live dashboard

```bash
python -m taskexchange.cli tasks --run-queue --watch --interval 2
```

### Profile leaderboard

```bash
python -m taskexchange.cli profiles --watch --interval 2
```

---

## Task states

Each task JSON is updated in-place with state transitions:

- `queued`
- `auctioned`
- `in_progress`
- `completed`
- `failed`

State history and metrics are written directly to the task file for easy inspection.

---

## What gets logged

Every run is appended to `task_runs.jsonl` with:

- task input
- bids
- stage traces
- subtask traces
- winner + profile stats
- credibility audit
- reputation update
- final result (cost/latency/calls)

---

## Notes

- Capabilities control **routing**, not magic permissions.
- URL-based tasks require retrieval support (`web-retrieval`) or provided source text.
- If evidence is missing, transparent `not_possible` outcomes are preferred over guessing.

