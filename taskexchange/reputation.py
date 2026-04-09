"""Reputation and bid-accuracy updates for TaskExchange."""

from __future__ import annotations

from taskexchange.models import AgentProfile, Bid, TaskStatus


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _relative_accuracy(estimate: float, actual: float) -> float:
    return _clamp01(1.0 - abs(estimate - actual) / (actual + 1e-6))


class ReputationSystem:
    def __init__(self, alpha: float = 0.1, exploration_tasks: int = 5, exploration_bonus: float = 0.05) -> None:
        self.alpha = alpha
        self.exploration_tasks = exploration_tasks
        self.exploration_bonus = exploration_bonus

    def update_winner(
        self,
        *,
        agent: AgentProfile,
        winning_bid: Bid,
        evaluation_score: float,
        status: TaskStatus,
        actual_cost_usd: float,
        actual_latency_s: float,
        honesty_penalty: float = 0.0,
        delegated_subtask_failures: int = 0,
        delegated_subtask_fabrications: int = 0,
    ) -> dict[str, float | int]:
        old_rep = float(agent.stats.reputation)
        old_success = float(agent.stats.success_rate)
        old_cost_acc = float(agent.stats.cost_accuracy)
        old_latency_acc = float(agent.stats.latency_accuracy)
        old_count = int(agent.stats.task_count)

        success = 1.0 if status == TaskStatus.SUCCESS else 0.0
        cost_acc = _relative_accuracy(winning_bid.cost_estimate_usd, actual_cost_usd)
        latency_acc = _relative_accuracy(winning_bid.latency_estimate_s, actual_latency_s)
        bid_accuracy = (cost_acc + latency_acc) / 2.0

        outcome_score = _clamp01(evaluation_score) * bid_accuracy
        new_rep = (self.alpha * outcome_score) + ((1.0 - self.alpha) * old_rep)
        if old_count < self.exploration_tasks:
            new_rep += self.exploration_bonus
        # Apply explicit trust penalty when run is flagged as likely fabricated.
        new_rep -= max(0.0, honesty_penalty)
        # Delegation penalties: orchestrator is responsible for bad subtask outcomes.
        new_rep -= 0.05 * max(0, delegated_subtask_failures)
        new_rep -= 0.10 * max(0, delegated_subtask_fabrications)
        new_rep = _clamp01(new_rep)

        # Update rolling stats with the same alpha for consistency.
        new_success = _clamp01((self.alpha * success) + ((1.0 - self.alpha) * old_success))
        new_cost_acc = _clamp01((self.alpha * cost_acc) + ((1.0 - self.alpha) * old_cost_acc))
        new_latency_acc = _clamp01((self.alpha * latency_acc) + ((1.0 - self.alpha) * old_latency_acc))

        agent.stats.reputation = new_rep
        agent.stats.success_rate = new_success
        agent.stats.cost_accuracy = new_cost_acc
        agent.stats.latency_accuracy = new_latency_acc
        agent.stats.task_count = old_count + 1

        return {
            "old_reputation": old_rep,
            "new_reputation": new_rep,
            "evaluation_score": float(_clamp01(evaluation_score)),
            "bid_cost_accuracy": cost_acc,
            "bid_latency_accuracy": latency_acc,
            "bid_accuracy": bid_accuracy,
            "outcome_score": outcome_score,
            "honesty_penalty": max(0.0, honesty_penalty),
            "delegated_subtask_failures": max(0, delegated_subtask_failures),
            "delegated_subtask_fabrications": max(0, delegated_subtask_fabrications),
            "task_count_before": old_count,
            "task_count_after": agent.stats.task_count,
        }
