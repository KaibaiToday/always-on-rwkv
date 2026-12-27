"""Unit tests for §10.4 Release Readiness Gate evaluator."""

from always_on.eval.thresholds import ReleaseMetrics, evaluate_release_gates


def test_release_gates_pass_and_fail_cases() -> None:
    ok = ReleaseMetrics(
        tag_pairing_rate=0.995,
        meaningless_speech_rate=0.02,
        think_leak_rate=0.01,
        response_p95_s=1.2,
        long_run_deadloop=False,
        goal_retention_rate=0.95,
        oneshot_recall_rate=0.92,
    )
    rep_ok = evaluate_release_gates(ok)
    assert rep_ok.passed is True
    assert rep_ok.failed_gates == ()

    bad = ReleaseMetrics(
        tag_pairing_rate=0.95,
        meaningless_speech_rate=0.10,
        think_leak_rate=0.08,
        response_p95_s=2.5,
        long_run_deadloop=True,
        goal_retention_rate=0.80,
        oneshot_recall_rate=0.70,
    )
    rep_bad = evaluate_release_gates(bad)
    assert rep_bad.passed is False
    assert len(rep_bad.failed_gates) == 7
