"""Per-type verifiable reward shaping for GRPO/DAPO and RAFT rejection sampling (§10.3)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardOutcome:
    """Observable rollout behavior signals (zero LLM judge)."""

    tags_valid: bool
    checklist_score: float = 1.0           # [0.0, 1.0]
    timely_reply: bool = True
    premature_interrupts: int = 0
    silence_correct: bool = True
    preemption_continued: bool = True
    think_leak_rate: float = 0.0           # [0.0, 1.0]
    recall_used_correctly: bool | None = None  # None when no recall occurred
    rep4: float = 0.0                      # [0.0, 1.0]
    goal_preserved: bool = True
    concise_bonus_eligible: bool = False
    output_chars: int = 0


@dataclass(frozen=True)
class RewardBreakdown:
    """Decomposed reward components and total scalar reward."""

    total: float
    hard_gated: bool
    components: dict[str, float]


def compute_verifiable_reward(outcome: RewardOutcome) -> RewardBreakdown:
    """Compute shaped verifiable reward, preventing silent-all and spam-all gaming."""
    if not outcome.tags_valid:
        return RewardBreakdown(
            total=-2.0,
            hard_gated=True,
            components={"tag_gate": -2.0},
        )

    comps: dict[str, float] = {
        "checklist": (2.0 * outcome.checklist_score) - 1.0,
        "timing": 0.5 if outcome.timely_reply else -0.5,
        "premature": -0.3 * outcome.premature_interrupts,
        "silence": 0.6 if outcome.silence_correct else -0.8,
        "preemption": 0.5 if outcome.preemption_continued else -0.6,
        "think_leak": -1.5 * max(0.0, outcome.think_leak_rate),
        "rep4": -1.2 * max(0.0, outcome.rep4 - 0.15) if outcome.rep4 > 0.15 else 0.0,
        "goal": 0.4 if outcome.goal_preserved else -0.8,
    }
    if outcome.recall_used_correctly is True:
        comps["recall"] = 0.5
    elif outcome.recall_used_correctly is False:
        comps["recall"] = -0.6
    else:
        comps["recall"] = 0.0

    # Length bonus only on tasks where conciseness is free (§10.3)
    if outcome.concise_bonus_eligible and 0 < outcome.output_chars <= 120:
        comps["concise"] = 0.2
    else:
        comps["concise"] = 0.0

    total = sum(comps.values())
    return RewardBreakdown(total=round(total, 4), hard_gated=False, components=comps)
