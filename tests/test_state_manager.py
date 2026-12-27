"""Unit tests for always_on.core.state (StateManager, StateVersion, replay_from_log)."""

from pathlib import Path
import pytest

from always_on.core.state import (
    StateManager,
    StateSnapshot,
    StateVersion,
    replay_from_log,
)
from always_on.runtime.worker import MockWorker


def _make_snap(
    step: int,
    wall_clock: float = 0.0,
    weight_sha: str = "w1",
    adapter_sha: str = "a1",
    tokenizer_sha: str = "t1",
    payload: object | None = None,
) -> StateSnapshot:
    return StateSnapshot(
        payload=payload if payload is not None else {"step": step, "vec": [step, step + 1]},
        step=step,
        weight_sha=weight_sha,
        adapter_sha=adapter_sha,
        tokenizer_sha=tokenizer_sha,
        wall_clock=wall_clock,
        injected_obs_count=step // 2,
    )


def test_ring_buffer_bounded_and_evicts_oldest() -> None:
    ver = StateVersion("w1", "a1", "t1")
    mgr = StateManager(version=ver, ring_size=4)

    for i in range(6):
        mgr.push_ring(_make_snap(step=i, wall_clock=float(i)))

    assert mgr.ring_size_current == 4
    latest = mgr.latest_ring()
    assert latest is not None
    assert latest.step == 5
    # Oldest remaining in ring should be step=2
    assert mgr.rollback_to(steps_back=10) == _make_snap(step=2, wall_clock=2.0)


def test_version_mismatch_rejected_everywhere(tmp_path: Path) -> None:
    ver = StateVersion("w1", "a1", "t1")
    mgr = StateManager(version=ver, ring_size=4, disk_dir=tmp_path)
    bad = _make_snap(step=1, weight_sha="w2")

    with pytest.raises(ValueError, match="version mismatch"):
        mgr.push_ring(bad)
    with pytest.raises(ValueError, match="version mismatch"):
        mgr.save_checkpoint("bad", bad, persist=True)
    with pytest.raises(ValueError, match="version mismatch"):
        mgr.fork(bad)

    # Save valid checkpoint to disk, then load with a different version manager
    good = _make_snap(step=3, wall_clock=3.0)
    mgr.save_checkpoint("good", good, persist=True)

    mgr2 = StateManager(version=StateVersion("w1", "a2", "t1"), disk_dir=tmp_path)
    with pytest.raises(ValueError, match="Disk checkpoint version mismatch"):
        mgr2.load_checkpoint("good")


def test_rollback_by_wall_clock_and_steps_back() -> None:
    ver = StateVersion("w1", "a1", "t1")
    mgr = StateManager(version=ver, ring_size=8)

    assert mgr.rollback_to(target_wall_clock=5.0) is None

    for i in range(5):
        mgr.push_ring(_make_snap(step=i * 10, wall_clock=float(i * 10)))

    # Exact and between-timestamp rollback
    snap = mgr.rollback_to(target_wall_clock=25.0)
    assert snap is not None and snap.step == 20

    # Target earlier than oldest clamps to oldest
    oldest = mgr.rollback_to(target_wall_clock=-1.0)
    assert oldest is not None and oldest.step == 0

    # steps_back=0 -> latest, steps_back=2 -> 2 back, steps_back=99 -> oldest
    assert mgr.rollback_to(steps_back=0).step == 40  # type: ignore[union-attr]
    assert mgr.rollback_to(steps_back=2).step == 20  # type: ignore[union-attr]
    assert mgr.rollback_to(steps_back=99).step == 0  # type: ignore[union-attr]


def test_named_checkpoints_memory_eviction_and_disk_roundtrip(tmp_path: Path) -> None:
    ver = StateVersion("w1", "a1", "t1")
    mgr = StateManager(version=ver, max_named=2, disk_dir=tmp_path)

    s1 = _make_snap(step=1, wall_clock=1.0, payload={"k": "v1"})
    s2 = _make_snap(step=2, wall_clock=2.0, payload={"k": "v2"})
    s3 = _make_snap(step=3, wall_clock=3.0, payload={"k": "v3"})

    p1 = mgr.save_checkpoint("c1", s1, persist=True)
    assert p1 is not None and p1.exists()
    mgr.save_checkpoint("c2", s2, persist=False)
    mgr.save_checkpoint("c3", s3, persist=False)

    # c1 was evicted from memory, but loads cleanly from disk
    loaded_c1 = mgr.load_checkpoint("c1")
    assert loaded_c1.step == 1
    assert loaded_c1.payload == {"k": "v1"}

    # Fresh manager pointing at same disk_dir loads c1
    mgr_fresh = StateManager(version=ver, disk_dir=tmp_path)
    assert mgr_fresh.load_checkpoint("c1").payload == {"k": "v1"}

    with pytest.raises(KeyError):
        mgr_fresh.load_checkpoint("missing")


def test_fork_creates_isolated_copy() -> None:
    ver = StateVersion("w1", "a1", "t1")
    mgr = StateManager(version=ver)
    orig = _make_snap(step=5, payload={"items": [1, 2]})

    branched = mgr.fork(orig)
    branched.payload["items"].append(3)

    assert orig.payload["items"] == [1, 2]
    assert branched.payload["items"] == [1, 2, 3]


def test_replay_from_log_with_mock_worker() -> None:
    worker = MockWorker()
    s0 = worker.initial_state()
    r1 = worker.prefill(s0, [10, 20])
    snap = worker.snapshot(r1.state)

    replayed = replay_from_log(worker, [[30, 40], [50]], base_snapshot=snap)
    assert replayed.step == 5
    assert replayed.history == [10, 20, 30, 40, 50]

    replayed_fresh = replay_from_log(worker, [[1, 2], [3]])
    assert replayed_fresh.step == 3
    assert replayed_fresh.history == [1, 2, 3]
