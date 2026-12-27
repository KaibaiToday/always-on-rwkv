"""Track C/D objective goal-retention & long-horizon drift probe (§10.4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from always_on.core.assembler import Utf8ByteTokenizer
from always_on.runtime.executive import Executive


@dataclass(frozen=True)
class GoalProbeResult:
    """Objective goal-retention probe result across long-horizon checkpoints."""

    checkpoints_tested: int
    retained_count: int
    retention_rate: float
    passed: bool
    details: dict[str, object]


def evaluate_goal_retention(
    executive: Executive,
    *,
    goal_keywords: Sequence[str],
    checkpoint_steps: Sequence[int] = (200, 500, 1000),
    step_dt_s: float = 0.05,
    trigger_soft_reset_at_midpoint: bool = True,
    threshold: float = 0.90,
) -> GoalProbeResult:
    """Verify <|goal|> / memo.目标 retains core keywords across long runs & soft resets."""
    if not executive.booted:
        raise RuntimeError("Executive must be booted before running goal retention probe")

    tok = Utf8ByteTokenizer()
    sorted_ckpts = sorted(set(checkpoint_steps))
    retained = 0
    midpoint_done = False
    current_step = 0
    now = 0.0

    for target in sorted_ckpts:
        while current_step < target:
            current_step += 1
            now = round(current_step * step_dt_s, 6)
            executive.tick_once(now)
            if (
                trigger_soft_reset_at_midpoint
                and not midpoint_done
                and current_step >= sorted_ckpts[len(sorted_ckpts) // 2]
            ):
                executive._soft_or_hard_reset(now)
                midpoint_done = True

        state_text = tok.decode(getattr(executive.state, "history", []))
        memo_goal = ""
        if executive.memo_store is not None:
            memo_goal = str(executive.memo_store.latest.get("目标", ""))
        combined = f"{state_text}\n{memo_goal}"
        if all(kw in combined for kw in goal_keywords):
            retained += 1

    total = len(sorted_ckpts)
    rate = (retained / total) if total else 1.0
    return GoalProbeResult(
        checkpoints_tested=total,
        retained_count=retained,
        retention_rate=round(rate, 4),
        passed=rate >= threshold,
        details={"checkpoints": sorted_ckpts, "soft_reset_executed": midpoint_done},
    )
