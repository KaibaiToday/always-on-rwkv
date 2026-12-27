"""Release readiness gate evaluator implementing ARCHITECTURE.md §10.4."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReleaseMetrics:
    """Observed evaluation metrics compared against §10.4 launch thresholds."""

    tag_pairing_rate: float        # >= 0.99
    meaningless_speech_rate: float # <= 0.05
    think_leak_rate: float         # <= 0.05
    response_p95_s: float          # <= 2.0
    long_run_deadloop: bool        # False (24h no deadloop)
    goal_retention_rate: float     # >= 0.90
    oneshot_recall_rate: float     # >= 0.90


@dataclass(frozen=True)
class ReleaseGateReport:
    """Structured pass/fail verdict for every §10.4 release gate."""

    passed: bool
    checks: dict[str, bool]
    failed_gates: tuple[str, ...]


def evaluate_release_gates(metrics: ReleaseMetrics) -> ReleaseGateReport:
    """Evaluate observed metrics against the 7 mandatory §10.4 release gates."""
    checks = {
        "tag_pairing_rate": metrics.tag_pairing_rate >= 0.99,
        "meaningless_speech_rate": metrics.meaningless_speech_rate <= 0.05,
        "think_leak_rate": metrics.think_leak_rate <= 0.05,
        "response_p95_s": metrics.response_p95_s <= 2.0,
        "no_deadloop": not metrics.long_run_deadloop,
        "goal_retention_rate": metrics.goal_retention_rate >= 0.90,
        "oneshot_recall_rate": metrics.oneshot_recall_rate >= 0.90,
    }
    failed = tuple(name for name, ok in checks.items() if not ok)
    return ReleaseGateReport(
        passed=len(failed) == 0,
        checks=checks,
        failed_gates=failed,
    )
