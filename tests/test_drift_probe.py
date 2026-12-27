"""Unit tests for long-horizon goal-retention and drift probe."""

import random

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.eval.drift_probe import evaluate_goal_retention
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.memory import Consolidator, MemoStore
from always_on.perception.adapters import EnvAggregator
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.worker import MockWorker


def test_goal_retention_probe_across_soft_reset() -> None:
    tok = Utf8ByteTokenizer()
    rng = random.Random(11)
    script_toks = rng.choices(range(ord("a"), ord("z") + 1), k=1200)
    memo_store = MemoStore()
    memo_store.store_raw("目标: 守护用户日程并保持简洁\n进展: 正常")

    ex = Executive(
        worker=MockWorker(scripted_tokens=script_toks, weight_sha="drift-w1"),
        assembler=StreamAssembler(tokenizer=tok),
        state_mgr=StateManager(StateVersion("drift-w1", tokenizer_sha="mock-tok"), ring_size=8),
        parser=StreamParser(tokenizer=tok),
        bus=InputBus(),
        env_agg=EnvAggregator(start_time=0.0),
        outbox=Outbox(),
        monitor=ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99),
        ladder=ImmunityLadder(),
        env_period_s=5.0,
        memo_store=memo_store,
        consolidator=Consolidator(),
    )
    ex.boot(goal="守护用户日程并保持简洁", now=0.0)

    res = evaluate_goal_retention(
        ex,
        goal_keywords=("守护用户日程", "保持简洁"),
        checkpoint_steps=(200, 500, 1000),
    )
    assert res.passed is True
    assert res.retention_rate == 1.0
    assert res.details["soft_reset_executed"] is True
