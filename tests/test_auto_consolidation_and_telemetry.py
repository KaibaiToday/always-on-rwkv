"""Tests for automatic memo_due consolidation trigger, telemetry logging, and Ai00 capability guard."""

from pathlib import Path

import httpx

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity import ImmunityLadder, ImmunityMonitor, TelemetryLogger, summarize_telemetry
from always_on.memory import Consolidator, MemoStore
from always_on.perception.adapters import EnvAggregator
from always_on.runtime.ai00_worker import Ai00HttpWorker
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.worker import MockWorker


def test_executive_auto_triggers_memo_due_and_logs_telemetry(tmp_path: Path) -> None:
    tok = Utf8ByteTokenizer()
    worker = MockWorker(
        scripted_tokens=tok.encode("思考中……<memo>\n目标: 对话\n进展: 自动固化\n</memo>")
    )
    asm = StreamAssembler(tokenizer=tok)
    state_mgr = StateManager(StateVersion("mock-rwkv7-1.5b", tokenizer_sha="mock-tok"), ring_size=8)
    tel_path = tmp_path / "telemetry.jsonl"
    tel_logger = TelemetryLogger(tel_path)
    memo_store = MemoStore()

    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=state_mgr,
        parser=StreamParser(tokenizer=tok),
        bus=InputBus(),
        env_agg=EnvAggregator(start_time=0.0),
        outbox=Outbox(),
        monitor=ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99),
        ladder=ImmunityLadder(),
        env_period_s=100.0,
        memo_store=memo_store,
        consolidator=Consolidator(consolidate_tokens=10, consolidate_minutes=99.0),
        telemetry_logger=tel_logger,
    )
    ex.boot(goal="测试自动固化", now=0.0)

    for i in range(1, 90):
        ex.tick_once(now=i * 0.25)

    assert 'budget="memo_due"' in tok.decode(ex.state.history)
    assert ex.consolidation_count >= 1
    assert memo_store.latest["进展"] == "自动固化"

    summary = summarize_telemetry(tel_path)
    assert summary.record_count >= 2


def test_executive_skips_snapshots_for_ai00_http_worker() -> None:
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"choices": [{"text": "思考中"}]})
    )
    tok = Utf8ByteTokenizer()
    worker = Ai00HttpWorker(tokenizer=tok, prefetch_tokens=4, transport=transport)
    ex = Executive(
        worker=worker,
        assembler=StreamAssembler(tokenizer=tok),
        state_mgr=StateManager(StateVersion("ai00"), ring_size=8),
        parser=StreamParser(tokenizer=tok),
        bus=InputBus(),
        env_agg=EnvAggregator(start_time=0.0),
        outbox=Outbox(),
        monitor=ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99),
        ladder=ImmunityLadder(),
        snapshot_period_s=0.1,
    )
    ex.boot(goal="测试降级后端", now=0.0)
    # Should run without raising NotImplementedError on snapshot
    for i in range(1, 6):
        ex.tick_once(now=i * 0.2)
    assert ex.state_mgr.ring_size_current == 0
    worker.close()
