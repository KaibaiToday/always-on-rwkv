"""Immunity intervention ladder L0-L4 (§8.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from always_on.core.state import StateManager, StateSnapshot
from always_on.immunity.monitor import ImmunityLevel, ImmunityMetrics

if TYPE_CHECKING:
    from always_on.runtime.worker import SamplingConfig


@dataclass(frozen=True)
class InterventionResult:
    """Outcome of executing an immunity ladder action."""

    level: ImmunityLevel
    action: str
    env_note: str | None = None
    rollback_snapshot: StateSnapshot | None = None
    sampling_updated: bool = False


class ImmunityLadder:
    """Executes orchestrator-side L0-L4 interventions decoupled from model cognition."""

    def intervene(
        self,
        level: ImmunityLevel,
        metrics: ImmunityMetrics,
        sampling: SamplingConfig,
        state_mgr: StateManager,
        now: float,
    ) -> InterventionResult:
        """Apply the appropriate intervention for the given ImmunityLevel."""
        if level == ImmunityLevel.OK:
            return InterventionResult(level=level, action="noop")

        if level == ImmunityLevel.L0_SAMPLING:
            sampling.repetition_penalty = min(1.25, sampling.repetition_penalty + 0.05)
            sampling.top_p = max(0.5, sampling.top_p - 0.05)
            return InterventionResult(
                level=level,
                action="adjust_sampling",
                sampling_updated=True,
            )

        if level == ImmunityLevel.L1_ENV_NOTE:
            if metrics.rep4 >= 0.15:
                note = "loop"
            elif metrics.novelty < 0.25:
                note = "stale"
            else:
                note = "budget"
            return InterventionResult(
                level=level,
                action="inject_env_note",
                env_note=note,
            )

        if level == ImmunityLevel.L2_ROLLBACK:
            snap = state_mgr.rollback_to(target_wall_clock=now - 30.0)
            return InterventionResult(
                level=level,
                action="rollback_snapshot",
                rollback_snapshot=snap,
            )

        if level == ImmunityLevel.L3_SOFT_RESET:
            return InterventionResult(
                level=level,
                action="soft_reset",
            )

        return InterventionResult(
            level=ImmunityLevel.L4_HARD_RESTART,
            action="hard_restart",
        )
