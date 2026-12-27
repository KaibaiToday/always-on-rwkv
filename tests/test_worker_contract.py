"""Smoke tests for config loading and ModelWorker / MockWorker contract."""

from pathlib import Path
import pytest

from always_on.config import load_config
from always_on.runtime.worker import MockWorker, SamplingConfig

ROOT = Path(__file__).resolve().parents[1]


def test_local_and_cloud_configs_load_validly() -> None:
    local_cfg = load_config(ROOT / "configs" / "local_dev.yaml")
    cloud_cfg = load_config(ROOT / "configs" / "cloud_gpu.yaml")

    assert local_cfg["worker"]["backend"] == "mock"
    assert local_cfg["state"]["ring_size"] <= 16
    assert local_cfg["recall"]["backend"] == "bm25"

    assert cloud_cfg["worker"]["backend"] == "cuda_torch"
    assert cloud_cfg["state"]["ring_size"] == 120


def test_mock_worker_prefill_nll_content_span() -> None:
    worker = MockWorker(default_nll=1.0, nll_overrides={42: 5.0, 43: 7.0})
    state = worker.initial_state()

    # Tokens [10, 42, 43, 11] where content_span=(1, 3) selects [42, 43]
    res = worker.prefill(state, [10, 42, 43, 11], content_span=(1, 3))
    assert res.state.step == 4
    assert res.nll_per_token == [1.0, 5.0, 7.0, 1.0]
    assert res.nll_mean == pytest.approx(6.0)


def test_mock_worker_step_and_snapshot_rollback() -> None:
    worker = MockWorker(scripted_tokens=[101, 102, 103])
    sampling = SamplingConfig()

    s0 = worker.initial_state()
    r1 = worker.step(s0, sampling)
    assert r1.token_id == 101
    snap = worker.snapshot(r1.state)

    r2 = worker.step(r1.state, sampling)
    assert r2.token_id == 102
    assert r2.state.step == 2

    restored = worker.restore(snap)
    assert restored.step == 1
    assert restored.history == [101]


def test_mock_worker_rejects_mismatched_weight_snapshot() -> None:
    w1 = MockWorker(weight_sha="sha-a")
    w2 = MockWorker(weight_sha="sha-b")
    snap = w1.snapshot(w1.initial_state())

    with pytest.raises(ValueError, match="weight_sha mismatch"):
        w2.restore(snap)
