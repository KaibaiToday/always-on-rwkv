"""Property, fuzz, stress, and AST architecture-isolation invariant tests."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import random

from always_on.core.assembler import Utf8ByteTokenizer
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.core.state import StateManager, StateSnapshot, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.monitor import ImmunityMonitor
from always_on.runtime.parser import ParserState, StreamParser

ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_core_package_has_zero_runtime_or_heavy_ml_imports() -> None:
    """AST static check enforcing always_on/core/ remains pure and decoupled."""
    forbidden_prefixes = ("always_on.runtime", "torch", "transformers", "httpx", "fastapi")
    core_dir = ROOT / "always_on" / "core"
    for py_file in core_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"{py_file.name} imports forbidden module {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"{py_file.name} imports from forbidden module {node.module}"
                )


def test_stream_parser_fuzz_300_random_streams() -> None:
    """Fuzz StreamParser with random tags, partial tags, UTF-8 fragments, and aborts."""
    rng = random.Random(20261227)
    tok = Utf8ByteTokenizer()
    fragments = [
        b"<think>",
        b"</think>",
        b"<tool>",
        b"</tool>",
        b"<memo>",
        b"</memo>",
        b"<to",
        b"</to",
        b"\xe4\xb8\xad",       # valid Chinese UTF-8
        b"\xe4\xb8",           # truncated UTF-8
        b"\xff\xfe",           # invalid UTF-8 bytes
        b"hello world\n",
        b"a < b",
    ]

    for _ in range(300):
        parser = StreamParser(tokenizer=tok)
        if rng.random() < 0.5:
            parser.on_orchestrator_open_think()
        for _ in range(rng.randint(5, 25)):
            chunk = rng.choice(fragments)
            for b in chunk:
                parser.push(b)
                if parser.state in (ParserState.TOOL, ParserState.MEMO):
                    assert parser.in_atomic_segment() is True
                else:
                    assert parser.in_atomic_segment() is False
            if rng.random() < 0.1:
                parser.on_abort()
                assert parser.state == ParserState.OUTSIDE
                assert parser.in_atomic_segment() is False
        parser.take_tool_events()
        while parser.memo_closed():
            parser.take_memo()


def test_immunity_monitor_and_state_manager_10k_stress_bounded() -> None:
    """10,000-token stress test verifying finite metrics and bounded ring memory."""
    rng = random.Random(99)
    mon = ImmunityMonitor()
    mgr = StateManager(StateVersion("w1"), ring_size=8)

    for step in range(10000):
        tid = rng.randint(1, 500)
        mon.observe_token(tid, seg_len=step % 500, tool_len=0, state_norm=10.0 + (step % 3) * 0.1)
        if step % 100 == 0:
            mgr.push_ring(StateSnapshot(payload={"s": step}, step=step, weight_sha="w1", wall_clock=float(step)))
            assert mgr.ring_size_current <= 8

    m = mon.metrics(now=10000.0)
    assert math.isfinite(m.rep4)
    assert math.isfinite(m.novelty)
    assert 0.0 <= m.rep4 <= 1.0
    assert 0.0 <= m.novelty <= 1.0
    assert mgr.ring_size_current == 8


def test_outbox_fuzz_300_iterations_respects_all_bounds() -> None:
    """300-iteration Outbox fuzz verifying max_chars, min_interval, and max_per_minute."""
    rng = random.Random(77)
    outbox = Outbox(min_interval_s=2.0, max_per_minute=12, max_chars=50, dedup_similarity=0.9)
    now = 0.0
    sent_times: list[float] = []

    for i in range(300):
        now += rng.uniform(0.1, 3.0)
        text = "".join(rng.choices("abcdefg你好世界 \n", k=rng.randint(0, 80)))
        res = outbox.send(text, now=now, event_id=i)
        if res.status == "delivered":
            assert len(outbox.delivered_history[-1]) <= 50
            if sent_times:
                assert (now - sent_times[-1]) >= 2.0
            sent_times.append(now)
            recent_1m = [t for t in sent_times if (now - t) <= 60.0]
            assert len(recent_1m) <= 12


def test_rwkv_world_tokenizer_fuzz_200_mixed_strings() -> None:
    """200-string fuzz test on real 65k RWKV World vocab verifying exact round-trip."""
    tok = RwkvWorldTokenizer(VOCAB_PATH)
    rng = random.Random(1234)
    alphabet = list("你好世界报告进度今天周五abcXYZ0123456789<env>\"' \n\t😀🚀")

    for _ in range(200):
        s = "".join(rng.choices(alphabet, k=rng.randint(1, 64)))
        ids = tok.encode(s)
        assert tok.decode(ids) == s
