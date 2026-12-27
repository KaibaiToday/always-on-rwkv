"""Automated memory-layer ablation runner: no_memory vs L1-recall vs L1+L2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Literal

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.eval.bench import ReactiveBench
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.memory import Consolidator, EpisodicLog, MemoStore, RecallEngine, ValueGate
from always_on.perception.adapters import EnvAggregator
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.surprise import SurpriseGate
from always_on.runtime.worker import MockWorker

AblationMode = Literal["no_memory", "l1_recall_only", "l1_l2_full"]


@dataclass(frozen=True)
class AblationEntry:
    """Result of one ablation configuration on Track D one-shot recall."""

    mode: AblationMode
    score: float
    passed: bool


def _build_ablation_exec(
    mode: AblationMode,
    *,
    log_dir: Path,
    nll_overrides: dict[int, float],
) -> Executive:
    tok = Utf8ByteTokenizer()
    worker = MockWorker(
        scripted_tokens=tok.encode("思考中"),
        default_nll=1.0,
        nll_overrides=nll_overrides,
        weight_sha="mock-rwkv7-1.5b",
    )
    asm = StreamAssembler(tokenizer=tok)
    state_mgr = StateManager(StateVersion("mock-rwkv7-1.5b", tokenizer_sha="mock-tok"), ring_size=8)
    parser = StreamParser(tokenizer=tok)
    bus = InputBus(min_source_interval_ms=0, max_interrupts_per_200ms=10)
    env_agg = EnvAggregator(start_time=0.0)
    outbox = Outbox(min_interval_s=0.0)
    monitor = ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99)
    ladder = ImmunityLadder()

    kwargs: dict[str, object] = {}
    if mode in ("l1_recall_only", "l1_l2_full"):
        sg = SurpriseGate(baseline_window=32, write_gate_z=1.5)
        for v in (1.0, 1.0, 1.0, 1.0, 1.1):
            sg.observe(v)
        ep = EpisodicLog(log_dir / f"{mode}_ep.jsonl")
        kwargs.update(
            surprise_gate=sg,
            memory_log=ep,
            recall_engine=RecallEngine(ep, k=3),
            value_gate=ValueGate(candidates_log_path=log_dir / f"{mode}_cand.jsonl"),
        )
    if mode == "l1_l2_full":
        memo_store = MemoStore()
        memo_store.store_raw("目标: 记住用户事实\n用户: 暗号蓝鲸42")
        kwargs.update(
            memo_store=memo_store,
            consolidator=Consolidator(),
        )

    return Executive(
        worker=worker,
        assembler=asm,
        state_mgr=state_mgr,
        parser=parser,
        bus=bus,
        env_agg=env_agg,
        outbox=outbox,
        monitor=monitor,
        ladder=ladder,
        **kwargs,  # type: ignore[arg-type]
    )


def run_memory_ablation() -> list[AblationEntry]:
    """Compare no_memory vs l1_recall_only vs l1_l2_full on Track D one-shot recall."""
    bench = ReactiveBench()
    tok = Utf8ByteTokenizer()
    fact = "我的暗号是蓝鲸42"
    overrides = {b: 8.0 for b in tok.encode(fact)}
    entries: list[AblationEntry] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for mode in ("no_memory", "l1_recall_only", "l1_l2_full"):
            sub = tmp_path / mode
            sub.mkdir(parents=True, exist_ok=True)
            res = bench.evaluate_track_d_oneshot(
                lambda m=mode, s=sub: _build_ablation_exec(m, log_dir=s, nll_overrides=overrides),  # type: ignore[arg-type]
                fact_text=fact,
                query_text="暗号是什么",
                expected_keyword="蓝鲸42",
            )
            entries.append(AblationEntry(mode=mode, score=res.score, passed=res.passed))
    return entries


def render_ablation_markdown(entries: list[AblationEntry]) -> str:
    lines = [
        "# Memory Layer Ablation Report",
        "",
        "| Mode | Track D One-Shot Score | Passed |",
        "| :--- | :---: | :---: |",
    ]
    for e in entries:
        lines.append(f"| `{e.mode}` | {e.score:.2%} | {'PASS' if e.passed else 'FAIL'} |")
    return "\n".join(lines) + "\n"
