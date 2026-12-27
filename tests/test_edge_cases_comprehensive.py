"""Comprehensive edge-case tests across memory, outbox, state, train, and telemetry."""

from pathlib import Path
import numpy as np
import pytest

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateSnapshot, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.telemetry import summarize_telemetry
from always_on.memory import EpisodicLog, HybridRecallEngine, RecallEngine
from always_on.runtime.surprise import SurpriseGate
from always_on.train.consolidate_l3 import L3ConsolidationPipeline
from always_on.train.dataset import build_training_sample, pack_bfd
from always_on.train.synth import synthesize_trajectory


def test_edge_cases_surprise_recall_outbox_state_and_train(tmp_path: Path) -> None:
    # 1. SurpriseGate with zero variance baseline
    sg = SurpriseGate()
    assert sg.observe(1.0).z_score == 0.0
    assert sg.observe(1.0).z_score == 0.0
    # Identical value -> z=0.0; higher value -> z=3.0 > 2.0
    assert sg.observe(1.0).z_score == 0.0
    assert sg.observe(2.0).should_write is True

    # 2. Empty EpisodicLog recall returns []
    empty_log = EpisodicLog(tmp_path / "empty_ep.jsonl")
    assert RecallEngine(empty_log).retrieve("anything", now=1.0) == []

    # 3. HybridRecallEngine with zero-norm vector & hourly cap=1
    ep_log = EpisodicLog(tmp_path / "hyb_ep.jsonl")
    ep_log.append(timestamp="09:00:00", kind="input", speaker="user", text="测试文本", surprise=3.0, z_score=2.5)
    hyb = HybridRecallEngine(ep_log, embed_fn=lambda _: np.zeros(4, dtype=np.float32), max_per_hour=1)
    assert len(hyb.retrieve("测试", now=1.0)) == 1
    assert hyb.retrieve("测试", now=2.0) == []  # hourly cap hit

    # 4. Outbox sink exception returns status="failed"
    def broken_sink(_: str) -> None:
        raise RuntimeError("network down")

    outbox = Outbox(min_interval_s=0.0, sink=broken_sink)
    res_fail = outbox.send("hello", now=1.0, event_id=1)
    assert res_fail.status == "failed"
    assert res_fail.reason == "RuntimeError"

    # 5. StateManager validation errors
    with pytest.raises(ValueError):
        StateManager(StateVersion("w1"), ring_size=0)
    mgr = StateManager(StateVersion("w1"), ring_size=2)
    mgr.push_ring(StateSnapshot(payload={}, step=1, weight_sha="w1"))
    with pytest.raises(ValueError):
        mgr.rollback_to(steps_back=-1)

    # 6. pack_bfd oversized sample raises ValueError
    asm = StreamAssembler(tokenizer=Utf8ByteTokenizer())
    s = build_training_sample("s0", "T1", synthesize_trajectory("T1", asm, seed=0))
    with pytest.raises(ValueError, match="exceeds max_length"):
        pack_bfd([s], max_length=5)

    # 7. L3ConsolidationPipeline with empty candidates -> accepted=False
    pipe = L3ConsolidationPipeline()
    plan = pipe.prepare_switch_manifest(
        candidates_path=tmp_path / "nonexistent_cand.jsonl",
        old_sample_ids=["o1"],
        adapter_version="v1",
        replay_from_checkpoint="m1",
        regression_scores={
            "general_before": 0.8, "general_after": 0.8,
            "protocol_before": 0.9, "protocol_after": 0.9,
            "persona_before": 0.9, "persona_after": 0.9,
        },
    )
    assert plan.accepted is False

    # 8. Empty telemetry file summary
    empty_tel = tmp_path / "empty_tel.jsonl"
    empty_tel.write_text("", encoding="utf-8")
    tsum = summarize_telemetry(empty_tel)
    assert tsum.record_count == 0
