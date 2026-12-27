"""Unit tests for ImmunityMonitor and L0-L4 ImmunityLadder."""

from always_on.core.state import StateManager, StateSnapshot, StateVersion
from always_on.immunity import ImmunityLadder, ImmunityLevel, ImmunityMonitor
from always_on.runtime.worker import SamplingConfig


def test_monitor_detects_rep4_loop_and_escalates_l0_to_l1() -> None:
    mon = ImmunityMonitor(rep4_warn=0.15, rep4_danger=0.98)
    # Repeat same 4-token pattern 20 times -> rep4 very high (> 0.15)
    for _ in range(20):
        for tid in (10, 11, 12, 13):
            mon.observe_token(tid, seg_len=100)

    # First two evaluations -> L0_SAMPLING, third -> L1_ENV_NOTE
    assert mon.level(1.0) == ImmunityLevel.L0_SAMPLING
    assert mon.level(2.0) == ImmunityLevel.L0_SAMPLING
    assert mon.level(3.0) == ImmunityLevel.L1_ENV_NOTE


def test_monitor_detects_think_leak_and_novelty_staleness() -> None:
    mon = ImmunityMonitor()
    mon.observe_output("我想我应该先想想再说", now=1.0)
    mon.observe_output("好的，没问题", now=2.0)
    m = mon.metrics(now=2.0)
    assert m.think_leak == 0.5
    assert m.tool_rate == 2

    # Feed identical tokens repeatedly after initial pass so novelty drops to 0.0
    for _ in range(30):
        mon.observe_token(7)
    m2 = mon.metrics(now=3.0)
    assert m2.novelty < 0.25


def test_high_surprise_z_alerts_without_cognitive_intervention() -> None:
    mon = ImmunityMonitor(surprise_danger_z=4.0)
    mon.observe_surprise(6.5)
    m = mon.metrics(now=1.0)
    assert m.suspicious_input is True
    # Must NOT escalate cognitive intervention solely due to surprise_z
    assert mon.level(1.0) == ImmunityLevel.OK


def test_nan_triggers_l4_hard_restart() -> None:
    mon = ImmunityMonitor()
    mon.observe_token(1, state_norm=float("nan"))
    assert mon.level(1.0) == ImmunityLevel.L4_HARD_RESTART


def test_ladder_executes_l0_through_l4_actions() -> None:
    ladder = ImmunityLadder()
    sampling = SamplingConfig(repetition_penalty=1.08, top_p=0.6)
    ver = StateVersion("w1")
    mgr = StateManager(ver, ring_size=8)
    mgr.push_ring(StateSnapshot(payload={"s": 1}, step=10, weight_sha="w1", wall_clock=10.0))
    mgr.push_ring(StateSnapshot(payload={"s": 2}, step=50, weight_sha="w1", wall_clock=50.0))

    mon = ImmunityMonitor()
    m = mon.metrics(now=50.0)

    r0 = ladder.intervene(ImmunityLevel.L0_SAMPLING, m, sampling, mgr, now=50.0)
    assert r0.sampling_updated is True
    assert sampling.repetition_penalty > 1.08
    assert sampling.top_p < 0.6

    r1 = ladder.intervene(ImmunityLevel.L1_ENV_NOTE, m, sampling, mgr, now=50.0)
    assert r1.env_note in ("loop", "stale", "budget")

    r2 = ladder.intervene(ImmunityLevel.L2_ROLLBACK, m, sampling, mgr, now=50.0)
    assert r2.rollback_snapshot is not None
    assert r2.rollback_snapshot.step == 10

    r3 = ladder.intervene(ImmunityLevel.L3_SOFT_RESET, m, sampling, mgr, now=50.0)
    assert r3.action == "soft_reset"

    r4 = ladder.intervene(ImmunityLevel.L4_HARD_RESTART, m, sampling, mgr, now=50.0)
    assert r4.action == "hard_restart"
