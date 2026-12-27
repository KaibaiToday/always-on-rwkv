"""On-policy GRPO/DAPO group-relative advantage & KL trust-region helpers (S4, §10.3)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from always_on.train.rewards import RewardBreakdown, RewardOutcome, compute_verifiable_reward


@dataclass(frozen=True)
class GRPOBatchStats:
    """Summary of a scored GRPO rollout group."""

    group_size: int
    mean_reward: float
    std_reward: float
    advantages: tuple[float, ...]
    hard_gated_fraction: float


def compute_group_advantages(
    outcomes: Sequence[RewardOutcome],
    *,
    eps: float = 1e-6,
) -> GRPOBatchStats:
    """Score a group of rollouts with verifiable rewards and normalize advantages."""
    if not outcomes:
        raise ValueError("outcomes must be non-empty")

    breakdowns: list[RewardBreakdown] = [compute_verifiable_reward(o) for o in outcomes]
    rewards = [b.total for b in breakdowns]
    n = len(rewards)
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)

    if std_r <= eps:
        advs = tuple(0.0 for _ in rewards)
    else:
        advs = tuple(round((r - mean_r) / (std_r + eps), 6) for r in rewards)

    gated = sum(1 for b in breakdowns if b.hard_gated) / n
    return GRPOBatchStats(
        group_size=n,
        mean_reward=round(mean_r, 4),
        std_reward=round(std_r, 4),
        advantages=advs,
        hard_gated_fraction=round(gated, 4),
    )


def dapo_clipped_objective(
    *,
    ratios: Sequence[float],
    advantages: Sequence[float],
    kl_divs: Sequence[float],
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_coef: float = 0.02,
) -> float:
    """Compute asymmetric DAPO clipped surrogate objective minus KL anchor penalty."""
    if not (len(ratios) == len(advantages) == len(kl_divs)) or not ratios:
        raise ValueError("ratios, advantages, and kl_divs must have identical non-zero length")

    total = 0.0
    for r, adv, kl in zip(ratios, advantages, kl_divs):
        unclipped = r * adv
        clipped_r = min(max(r, 1.0 - clip_low), 1.0 + clip_high)
        clipped = clipped_r * adv
        surr = min(unclipped, clipped)
        total += surr - kl_coef * max(0.0, kl)
    return round(total / len(ratios), 6)
