"""24-hour virtual-clock endurance, budget recovery, and telemetry stability test."""

from __future__ import annotations

from pathlib import Path

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.eval.drift_probe import evaluate_goal_retention
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.immunity.telemetry import TelemetryLogger, summarize_telemetry
from always_on.memory import Consolidator, EpisodicLog, MemoStore, RecallEngine, ValueGate
from always_on.perception.adapters import EnvAggregator, TextAdapter
from always_on.runtime.budget import BudgetController
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.surprise import SurpriseGate
from always_on.runtime.worker import MockWorker


def test_24h_clock_accelerated_endurance_and_budget_recovery(tmp_path: Path) -> None:
    tok = Utf8ByteTokenizer()
    asm = StreamAssembler(tok)
    cycle_1 = "思考1</think><tool>第1轮收到。</tool>整理1</think><memo>\n目标: 保持24小时稳定伴随\n进展: 第1轮完成\n偏好: 稳健\n</memo>"
    cycle_2 = "思考2</think><tool>第2轮收到。</tool>整理2</think><memo>\n目标: 保持24小时稳定伴随\n进展: 第2轮完成\n偏好: 稳健\n</memo>"
    cycle_3 = "思考3</think><tool>第3轮收到。</tool>整理3</think><memo>\n目标: 保持24小时稳定伴随\n进展: 第3轮完成\n偏好: 稳健\n</memo>"
    script = cycle_1 + cycle_2 + cycle_3
    worker = MockWorker(scripted_tokens=tok.encode(script))
    bus = InputBus()
    text_adapter = TextAdapter(bus)
    state_mgr = StateManager(ring_size=8, version=StateVersion("mock-rwkv7-1.5b", "", "mock-tok"))
    memory_log = EpisodicLog(tmp_path / "episodes.jsonl")
    recall_engine = RecallEngine(memory_log, k=2, max_per_hour=60)
    value_gate = ValueGate(candidates_log_path=tmp_path / "candidates.jsonl")
    memo_store = MemoStore()
    consolidator = Consolidator(consolidate_tokens=150, consolidate_minutes=60.0)
    telemetry_path = tmp_path / "telemetry.jsonl"
    telemetry_logger = TelemetryLogger(telemetry_path)
    budget = BudgetController(
        max_gen_tokens_per_hour=50,
        max_inject_tokens_per_hour=20000,
        low_power_think_hz=1.5,
    )

    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=state_mgr,
        parser=StreamParser(tok),
        bus=bus,
        env_agg=EnvAggregator(),
        outbox=Outbox(min_interval_s=0.0),
        monitor=ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99),
        ladder=ImmunityLadder(),
        env_period_s=60.0,
        think_hz=6.0,
        think_hz_idle=2.0,
        surprise_gate=SurpriseGate(baseline_window=32),
        memory_log=memory_log,
        recall_engine=recall_engine,
        value_gate=value_gate,
        memo_store=memo_store,
        consolidator=consolidator,
        telemetry_logger=telemetry_logger,
        budget_controller=budget,
    )

    ex.boot("保持24小时稳定伴随与目标对齐", now=0.0)

    saw_budget_low = False
    saw_budget_recovered = False

    # Simulate 24 virtual hours (0 -> 86400s)
    for hour in range(24):
        base_t = float(hour * 3600)
        if hour > 0 and hour % 4 == 0:
            text_adapter.push_text(f"第{hour}小时巡检：目标保持一致", now=base_t + 0.5)

        if hour == 0:
            for step_idx in range(160):
                t = 1.0 + step_idx * 0.01
                ex.tick_once(now=t)
                st = budget.status(t)
                if st.gen_budget_low:
                    saw_budget_low = True
                    assert ex.current_think_hz(t) <= 1.5
        else:
            for step_idx in range(4):
                t = base_t + 1.0 + step_idx * 1.0
                ex.tick_once(now=t)
                st = budget.status(t)
                if hour >= 2 and not st.gen_budget_low:
                    saw_budget_recovered = True

    # Trigger one explicit soft reset at hour 24
    ex._soft_or_hard_reset(now=86400.0)

    assert saw_budget_low is True
    assert saw_budget_recovered is True
    assert ex.consolidation_count >= 1
    assert state_mgr.ring_size_current <= 8

    summary = summarize_telemetry(telemetry_path)
    assert summary.nan_count == 0
    assert "L4" not in summary.interventions_by_level

    # Verify goal retention probe across soft reset
    probe = evaluate_goal_retention(
        ex,
        goal_keywords=("24小时", "稳定"),
        checkpoint_steps=(50, 100),
        trigger_soft_reset_at_midpoint=True,
    )
    assert probe.passed is True
