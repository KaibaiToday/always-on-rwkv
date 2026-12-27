"""Integration tests for BudgetController inside Executive and build_runtime."""

from __future__ import annotations

from pathlib import Path

from always_on.app import build_runtime
from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.perception.adapters import EnvAggregator
from always_on.runtime.budget import BudgetController
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.worker import MockWorker


def test_build_runtime_wires_budget_controller(tmp_path: Path) -> None:
    bundle = build_runtime("configs/local_dev.yaml", log_dir=tmp_path)
    assert isinstance(bundle.executive.budget_controller, BudgetController)


def test_executive_budget_controller_throttles_hz_and_sets_env_low() -> None:
    tok = Utf8ByteTokenizer()
    asm = StreamAssembler(tok)
    worker = MockWorker(scripted_tokens=tok.encode("持续思考中……"))
    budget = BudgetController(
        max_gen_tokens_per_hour=5,
        max_inject_tokens_per_hour=5000,
        low_power_think_hz=1.5,
    )
    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=StateManager(ring_size=8, version=StateVersion("mock", "v0", "sha")),
        parser=StreamParser(tok),
        bus=InputBus(),
        env_agg=EnvAggregator(),
        outbox=Outbox(),
        monitor=ImmunityMonitor(),
        ladder=ImmunityLadder(),
        think_hz=6.0,
        think_hz_idle=2.0,
        budget_controller=budget,
    )
    ex.boot("预算测试", now=0.0)
    assert budget.status(0.0).inject_tokens_1h > 0
    assert ex.current_think_hz(0.1) == 6.0

    for i in range(6):
        ex.tick_once(0.1 + i * 0.1)

    status = budget.status(0.6)
    assert status.gen_tokens_1h == 6
    assert status.gen_budget_low is True
    assert ex.current_think_hz(0.6) == 1.5
    rendered_env = ex.env_agg.render(0.6, "2026-12-27T17:30:00")
    assert rendered_env.budget == "low"
