"""Tests for L2 immunity rollback + post-snapshot external observation replay (§9.3)."""

from pathlib import Path

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.memory import EpisodicLog, RecallEngine
from always_on.perception.adapters import EnvAggregator, TextAdapter
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.worker import MockWorker


def test_l2_rollback_replays_post_snapshot_events_and_recall(tmp_path: Path) -> None:
    tok = Utf8ByteTokenizer()
    # Loop on identical tokens so rep4 exceeds danger threshold after t=10
    loop_tokens = [77] * 80
    worker = MockWorker(scripted_tokens=loop_tokens, weight_sha="mock-rwkv7-1.5b")
    asm = StreamAssembler(tokenizer=tok)
    state_mgr = StateManager(StateVersion("mock-rwkv7-1.5b", tokenizer_sha="mock-tok"), ring_size=16)

    ep_log = EpisodicLog(tmp_path / "ep.jsonl")
    ep_log.append(timestamp="09:00:00", kind="input", speaker="user", text="之前约定了周三开会", surprise=3.0, z_score=2.5)
    recall_eng = RecallEngine(ep_log, k=3)

    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=state_mgr,
        parser=StreamParser(tokenizer=tok),
        bus=InputBus(min_source_interval_ms=0, max_interrupts_per_200ms=10),
        env_agg=EnvAggregator(start_time=0.0),
        outbox=Outbox(min_interval_s=0.0),
        monitor=ImmunityMonitor(rep4_warn=0.15, rep4_danger=0.30),
        ladder=ImmunityLadder(),
        env_period_s=100.0,
        snapshot_period_s=5.0,
        recall_engine=recall_eng,
    )
    ex.boot(goal="测试回滚重放", now=0.0)
    ad = TextAdapter(ex.bus)

    # Event BEFORE snapshot at t=5.0
    ad.push_text("旧消息不要重放", now=1.0)
    ex.tick_once(1.0)

    # Take snapshots up to t=10.0, then inject post-snapshot event at t=12.0
    ex.tick_once(5.0)   # snapshot at wall_clock=5.0
    ex.tick_once(10.0)  # snapshot at wall_clock=10.0

    ad.push_text("周三开会吗", now=12.0)
    ex.tick_once(12.0)

    # Continue stepping until rep4 triggers L2_ROLLBACK around t=45.0 (rollback target = now-30 = 15.0 -> picks t=10.0 snapshot)
    rollback_seen = False
    for step_i in range(1, 50):
        info = ex.tick_once(12.0 + step_i * 1.0)
        if info["immunity_action"] == "rollback_snapshot":
            rollback_seen = True
            break

    assert rollback_seen is True
    hist_text = tok.decode(ex.state.history)
    # Post-snapshot event at t=12.0 was replayed + recall re-triggered
    assert hist_text.count("周三开会吗") >= 2
    assert "之前约定了周三开会" in hist_text
    # Pre-snapshot event at t=1.0 was NOT replayed again (appears only once)
    assert hist_text.count("旧消息不要重放") == 1
