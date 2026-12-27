"""Unit tests for deterministic stream replay and counterfactual fork utility."""

import json
from pathlib import Path

from always_on.core import (
    StateManager,
    StateVersion,
    load_stream_events,
    run_counterfactual_fork,
)
from always_on.runtime.worker import MockWorker, SamplingConfig


def test_load_stream_events_and_counterfactual_fork(tmp_path: Path) -> None:
    log_path = tmp_path / "stream.jsonl"
    log_path.write_text(
        json.dumps({"kind": "env", "t": 1.0}) + "\n" + json.dumps({"kind": "input", "t": 2.0}) + "\n",
        encoding="utf-8",
    )
    events = load_stream_events(log_path)
    assert len(events) == 2
    assert events[1]["kind"] == "input"

    w_a = MockWorker(scripted_tokens=[10, 11, 12, 13], weight_sha="w1")
    w_b = MockWorker(scripted_tokens=[10, 11, 99, 13], weight_sha="w1")
    mgr = StateManager(StateVersion("w1", tokenizer_sha="mock-tok"), ring_size=8)

    s0 = w_a.prefill(w_a.initial_state(), [1, 2, 3]).state
    base_snap = w_a.snapshot(s0)

    diff = run_counterfactual_fork(
        worker_a=w_a,
        worker_b=w_b,
        state_mgr=mgr,
        base_snapshot=base_snap,
        branch_a_chunks=[[20, 21]],
        branch_b_chunks=[[30, 31]],
        steps=4,
        sampling=SamplingConfig(),
    )
    assert diff.diverged is True
    assert diff.first_divergent_step == 2
    assert diff.branch_a_outputs == (10, 11, 12, 13)
    assert diff.branch_b_outputs == (10, 11, 99, 13)
