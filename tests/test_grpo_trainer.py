"""Unit tests for GRPO group-relative advantage and DAPO clipped objective."""

import pytest

from always_on.train.grpo_trainer import compute_group_advantages, dapo_clipped_objective
from always_on.train.rewards import RewardOutcome


def test_grpo_group_advantages_and_dapo_objective() -> None:
    outcomes = [
        RewardOutcome(tags_valid=True, checklist_score=1.0, recall_used_correctly=True, rep4=0.02),
        RewardOutcome(tags_valid=True, checklist_score=0.5, think_leak_rate=0.2, rep4=0.10),
        RewardOutcome(tags_valid=False),
        RewardOutcome(tags_valid=True, checklist_score=0.0, silence_correct=False),
    ]
    stats = compute_group_advantages(outcomes)
    assert stats.group_size == 4
    assert stats.hard_gated_fraction == 0.25
    assert sum(stats.advantages) == pytest.approx(0.0, abs=1e-4)
    # Best rollout has highest positive advantage; invalid tags has negative advantage
    assert stats.advantages[0] > 0.0
    assert stats.advantages[2] < 0.0

    # Zero-variance group yields all-zero advantages
    same = compute_group_advantages([outcomes[0], outcomes[0]])
    assert same.advantages == (0.0, 0.0)

    obj = dapo_clipped_objective(
        ratios=[1.0, 1.5, 0.5, 1.0],
        advantages=stats.advantages,
        kl_divs=[0.01, 0.02, 0.01, 0.01],
    )
    assert isinstance(obj, float)
