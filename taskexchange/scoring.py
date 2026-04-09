"""TaskExchange scoring and winner selection."""

from __future__ import annotations

from taskexchange.models import AgentProfile, Bid, Task


def score_bid(
    *,
    bid: Bid,
    agent: AgentProfile,
    latency_weight: float = 0.1,
) -> float:
    denominator = max(
        bid.cost_estimate_usd + (latency_weight * bid.latency_estimate_s),
        1e-6,
    )
    return (bid.confidence * agent.stats.reputation) / denominator


def filter_by_constraints(task: Task, bids: list[Bid]) -> list[Bid]:
    c = task.constraints
    return [
        bid
        for bid in bids
        if bid.cost_estimate_usd <= c.max_budget
        and bid.latency_estimate_s <= c.max_latency
        and bid.confidence >= c.min_confidence
    ]


def filter_bids_with_residual_limits(
    *,
    task: Task,
    bids: list[Bid],
    residual_budget: float | None = None,
    residual_latency: float | None = None,
    allowed_agent_ids: set[str] | None = None,
) -> list[Bid]:
    c = task.constraints
    max_budget = min(c.max_budget, residual_budget) if residual_budget is not None else c.max_budget
    max_latency = min(c.max_latency, residual_latency) if residual_latency is not None else c.max_latency

    filtered: list[Bid] = []
    for bid in bids:
        if allowed_agent_ids is not None and bid.agent_id not in allowed_agent_ids:
            continue
        if bid.cost_estimate_usd > max_budget:
            continue
        if bid.latency_estimate_s > max_latency:
            continue
        if bid.confidence < c.min_confidence:
            continue
        filtered.append(bid)
    return filtered


def select_winner(
    *,
    task: Task,
    bids: list[Bid],
    agents_by_id: dict[str, AgentProfile],
    latency_weight: float = 0.1,
    residual_budget: float | None = None,
    residual_latency: float | None = None,
    allowed_agent_ids: set[str] | None = None,
) -> tuple[Bid, float]:
    eligible = filter_bids_with_residual_limits(
        task=task,
        bids=bids,
        residual_budget=residual_budget,
        residual_latency=residual_latency,
        allowed_agent_ids=allowed_agent_ids,
    )
    if not eligible:
        c = task.constraints
        max_budget = min(c.max_budget, residual_budget) if residual_budget is not None else c.max_budget
        max_latency = min(c.max_latency, residual_latency) if residual_latency is not None else c.max_latency
        reasons: list[str] = []
        for bid in bids:
            failed_checks: list[str] = []
            if allowed_agent_ids is not None and bid.agent_id not in allowed_agent_ids:
                failed_checks.append("agent not in allowed_subtask_allowlist")
            if bid.cost_estimate_usd > max_budget:
                failed_checks.append(f"cost {bid.cost_estimate_usd:.4f} > {max_budget:.4f}")
            if bid.latency_estimate_s > max_latency:
                failed_checks.append(f"latency {bid.latency_estimate_s:.2f}s > {max_latency:.2f}s")
            if bid.confidence < c.min_confidence:
                failed_checks.append(f"confidence {bid.confidence:.3f} < {c.min_confidence:.3f}")
            if not failed_checks:
                failed_checks.append("unknown")
            reasons.append(f"{bid.agent_id}: " + ", ".join(failed_checks))
        raise ValueError(
            "No eligible bids after applying constraints. "
            + " | ".join(reasons[:10])
        )

    best_bid: Bid | None = None
    best_score = float("-inf")
    for bid in eligible:
        agent = agents_by_id[bid.agent_id]
        score = score_bid(bid=bid, agent=agent, latency_weight=latency_weight)
        if score > best_score:
            best_score = score
            best_bid = bid

    if best_bid is None:
        raise ValueError("Failed to select winner from eligible bids")
    return best_bid, best_score
