# TaskExchange

A market-style orchestration engine for AI agents on AWS Bedrock. Tasks are auctioned to competing agent profiles, executed in agentic multi-turn loops, evaluated, and traced end-to-end — with a Kanban web UI for real-time monitoring.

---

## How it works

1. **Auction** — eligible profiles bid (confidence / cost / latency). Best score wins.
2. **Execution** — winner runs in agentic multi-turn mode via Bedrock Converse.
3. **Evaluation + Reputation** — output is scored; agent EMA reputation is updated.
4. **Storage** — full run trace (bids, stages, subtasks, cost) appended to JSONL.

Hybrid orchestration adds fixed stages around the winner:

```
retrieve  →  analyze  →  verify
               ↓
          (optional dynamic subtasks)
```

---

## Architecture

![TaskExchange System Flow](taskexchange-system-flow.png)

Diagram source: `taskexchange-system-flow.drawio`

---

## Project layout

```text
taskexchange/
  bedrock.py       Bedrock client + IAM role support
  config.py        .env loading
  models.py        Task / AgentProfile / Bid / ExecutionResult / Stage models
  registry.py      Profile loader + capability filter
  bidding.py       Concurrent bid calls to Bedrock (with fallback)
  scoring.py       Winner selection + constraint checks
  execution.py     Retrieve / analyze / verify executors (agentic loop)
  reputation.py    EMA reputation + honesty / delegation penalties
  storage.py       JSONL persistence
  engine.py        Orchestration core
  cli.py           CLI commands

webui/
  app.py           FastAPI routes + startup
  runner.py        Background task bridge (engine → FastAPI)
  db.py            SQLite helpers
  broadcaster.py   Server-Sent Events for live board updates
  static/
    index.html     Kanban board + task detail drawer
    style.css      Dark-theme UI
    app.js         Board logic, SSE client, drawer

tasks/examples/    Sample task JSON files
model_profiles.json
task_runs.jsonl    Run history (append-only JSONL)
```

---

## Quick start

### 1. Install deps

```bash
pip install -r requirements.txt
```

### 2. Configure env

```bash
cp .env.example .env
```

Required values in `.env`:

| Variable | Description |
|---|---|
| `AWS_ACCESS_KEY_ID` | AWS credentials |
| `AWS_SECRET_ACCESS_KEY` | AWS credentials |
| `BEDROCK_MODEL_ID` | e.g. `us.anthropic.claude-sonnet-4-6` |
| `BEDROCK_REGION` | e.g. `us-east-1` |
| `ROLE_ARN` | (optional) IAM role to assume |

### 3. Health check

```bash
python -m taskexchange.cli health
```

---

## Web UI

Start the server:

```bash
uvicorn webui.app:app --reload --port 8000
```

Open `http://localhost:8000` — you get a live Kanban board with six columns:

| Column | Meaning |
|---|---|
| Queued | Task created, not yet auctioned |
| Auctioned | Bid round complete, winner chosen |
| In Progress | Winner executing |
| Subtasking | Orchestrator spawning subtasks |
| Completed | Execution succeeded |
| Failed | Empty output, `not_possible` response, or error |

Click any card to open the **Task Detail Drawer**: full summary with input, output, model used, cost, latency, Bedrock call count, stage pipeline breakdown, subtask runs, all bids, and state timeline.

New tasks can be added directly from the board via the **+ New Task** button.

---

## CLI

### Run a single task

```bash
python -m taskexchange.cli run --task-file tasks/examples/extraction_task.json
```

### Live task dashboard

```bash
python -m taskexchange.cli tasks --run-queue --watch --interval 2
```

### Profile leaderboard

```bash
python -m taskexchange.cli profiles --watch --interval 2
```

---

## Logs

When running via the web UI, agentic activity streams directly to the uvicorn console:

```
21:05:12  INFO      taskexchange.engine   TASK START  type=research   caps=['reasoning', 'research']
21:05:12  INFO      taskexchange.engine   STAGE      retrieve    auctioning  1 capable agent(s)
21:05:13  INFO      taskexchange.bidding    BID  fetch-url    conf=0.90  est=$0.0010  lat=5.0s  | I can fetch URLs
21:05:13  INFO      taskexchange.engine   WINNER     fetch-url   score=0.8145  [stage=retrieve]
21:05:18  INFO      taskexchange.execution  FETCH  OK  chars=42300  url=https://arxiv.org/...
21:05:18  INFO      taskexchange.engine   STAGE      retrieve   done  cost=$0.00000  lat=5.21s  calls=1
21:05:19  INFO      taskexchange.execution  EXEC  agent=research-analyst  max_turns=4
21:05:21  INFO      taskexchange.execution    TURN  1/4  in=1240 out=312  cost=$0.00421  lat=2.34s
21:05:21  INFO      taskexchange.execution    TURN  converged at turn 1 — stopping early
21:05:21  INFO      taskexchange.engine   TASK END  status=failed  winner=research-analyst  score=0.0000  cost=$0.00421  lat=7.55s  calls=2  stages=2
```

Every run is also appended to `task_runs.jsonl` with the full trace: bids, stage traces, subtask traces, winner profile snapshot, credibility audit, reputation delta, and final result.

---

## Agent profiles

Profiles live in `model_profiles.json`. Each profile has:

- **capabilities** — controls routing (e.g. `reasoning`, `web-retrieval`, `verification`, `orchestrator`)
- **cost specs** — per-1M token pricing used in bid scoring
- **system prompt** — persona injected into every Bedrock call
- **reputation stats** — EMA-updated after each task (success rate, bid accuracy, honesty score)

All profiles share the same underlying Bedrock model in this POC — differentiation comes entirely from system prompts and capabilities.

---

## Transparency rules

- Agents that fabricate results (claim computed stats without evidence) receive an **honesty penalty** that reduces reputation.
- Agents that honestly declare `not_possible` are **not penalized** — the task is marked `failed` (not `completed`).
- Credibility audits run automatically; no special instructions needed in task definitions.
- URL-based tasks require a `web-retrieval` profile to run the `retrieve` stage first.

---

## Notes

- Capabilities control **routing**, not magic permissions.
- If source evidence is missing, transparent `not_possible` outcomes are preferred over hallucination.
- The `verifier` profile runs as a fixed final stage after every `analyze` — it cannot be the primary winner.
