"""Multi-cycle endurance test: 3 consolidation cycles + sleep replay + immunity recovery."""

from pathlib import Path

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity import ImmunityLadder, ImmunityMonitor, TelemetryLogger, summarize_telemetry
from always_on.memory import (
    Consolidator,
    EpisodicLog,
    MemoStore,
    RecallEngine,
    SleepReplayer,
    ValueGate,
)
from always_on.perception.adapters import EnvAggregator, SensorAdapter, TextAdapter
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.surprise import SurpriseGate
from always_on.runtime.worker import MockWorker


def test_three_cycle_endurance_with_consolidation_recall_and_sleep(tmp_path: Path) -> None:
    tok = Utf8ByteTokenizer()
    cycle_1 = "思考1</think><tool>第1轮回应。</tool>整理1</think><memo>\n目标: 长程对话\n进展: 第1轮完成\n待办: 跟进\n用户: 偏好简洁\n</memo>"
    cycle_2 = "思考2</think><tool>第2轮回应。</tool>整理2</think><memo>\n目标: 长程对话\n进展: 第2轮完成\n待办: 跟进\n用户: 偏好简洁\n</memo>"
    cycle_3 = "思考3</think><tool>第3轮回应。</tool>整理3</think><memo>\n目标: 长程对话\n进展: 第3轮完成\n待办: 无\n用户: 偏好简洁\n</memo>"
    script = cycle_1 + cycle_2 + cycle_3

    fact = "核心目标代号为北极星99"
    nll_overrides = {b: 8.5 for b in tok.encode(fact)}
    worker = MockWorker(
        scripted_tokens=tok.encode(script),
        default_nll=1.0,
        nll_overrides=nll_overrides,
        weight_sha="endurance-w1",
    )
    asm = StreamAssembler(tokenizer=tok)
    state_mgr = StateManager(StateVersion("endurance-w1", tokenizer_sha="mock-tok"), ring_size=8)
    ep_log = EpisodicLog(tmp_path / "ep.jsonl")
    sg = SurpriseGate(baseline_window=32, write_gate_z=1.5)
    for v in (1.0, 1.0, 1.0, 1.1):
        sg.observe(v)

    memo_store = MemoStore()
    tel_path = tmp_path / "tel.jsonl"
    delivered: list[str] = []
    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=state_mgr,
        parser=StreamParser(tokenizer=tok),
        bus=InputBus(min_source_interval_ms=0, max_interrupts_per_200ms=10),
        env_agg=EnvAggregator(start_time=0.0),
        outbox=Outbox(min_interval_s=0.0, sink=delivered.append),
        monitor=ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99),
        ladder=ImmunityLadder(),
        env_period_s=50.0,
        snapshot_period_s=1.0,
        surprise_gate=sg,
        memory_log=ep_log,
        recall_engine=RecallEngine(ep_log, k=3),
        value_gate=ValueGate(candidates_log_path=tmp_path / "cand.jsonl"),
        memo_store=memo_store,
        consolidator=Consolidator(consolidate_tokens=15, consolidate_minutes=99.0),
        telemetry_logger=TelemetryLogger(tel_path),
    )
    ex.boot(goal="三周期耐力测试", now=0.0)
    ad = TextAdapter(ex.bus)
    sensor = SensorAdapter("temp", ex.bus, high_threshold=30.0, low_threshold=25.0, unit="C")

    # Cycle 1: teach high-surprise fact + sensor event
    ad.push_text(fact, now=0.05)
    ch = sensor.observe(32.0, now=0.06)
    if ch:
        ex.env_agg.add_change(ch)
    for i in range(1, 160):
        ex.tick_once(now=0.1 + i * 0.01)

    # Cycle 2: soft reset + recall
    ex._soft_or_hard_reset(now=3.0)
    ad.push_text("北极星代号是什么", now=3.05)
    for i in range(1, 160):
        ex.tick_once(now=3.1 + i * 0.01)

    # Cycle 3: another soft reset + third memo
    ex._soft_or_hard_reset(now=6.0)
    ad.push_text("继续第3轮", now=6.05)
    for i in range(1, 160):
        ex.tick_once(now=6.1 + i * 0.01)

    assert len(delivered) == 3
    assert ex.consolidation_count >= 3
    assert state_mgr.ring_size_current <= 8
    assert max(ex.recall_hits) >= 1

    # Sleep replay at end of 3 cycles
    sleep_worker = MockWorker(scripted_tokens=tok.encode("<memo>\n目标: 长程对话\n进展: 睡眠收尾\n</memo>"))
    rep = SleepReplayer().run_sleep_replay(
        worker=sleep_worker,
        assembler=asm,
        goal=ex.goal,
        memory_log=ep_log,
        memo_store=memo_store,
    )
    assert rep.memo_updated is True
    assert memo_store.latest["进展"] == "睡眠收尾"
    assert summarize_telemetry(tel_path).record_count >= 1
