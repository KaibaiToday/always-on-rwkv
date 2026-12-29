"""Tests for official RWKV / HF corpus adapter and opt-out <abort/> injection."""

from __future__ import annotations

import json
from pathlib import Path

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.perception.adapters import EnvAggregator
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.live_demo import AlwaysOnLiveRuntime
from always_on.runtime.parser import StreamParser
from always_on.runtime.worker import MockWorker
from always_on.train.rwkv_corpus_adapter import (
    adapt_dialogue_to_always_on_segments,
    adapt_dialogue_to_rl_prompt_record,
    parse_dialogue_record,
)
from always_on.train.synth import audit_silent_think_masks, validate_trajectory
from scripts.adapt_rwkv_corpus import main as adapt_main

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_parse_dialogue_record_all_formats_and_adapt_zero_leaks() -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)

    # 1. Native RWKV User:/Assistant: with embedded <think>
    rwkv_row = {
        "text": (
            "System: 保持自然交流。\n\n"
            "User: 线性注意力和 softmax 注意力有什么核心区别？\n\n"
            "Assistant: <think>直接点出 O(1) 状态与 KV cache 差异即可。</think>"
            "线性注意力把历史压缩进固定大小状态矩阵，推理是 O(1) 复杂度。\n\n"
            "User: 那适合一直常驻运行吗？\n\n"
            "Assistant: 非常适合，内存和单步计算不会随时间线性膨胀。"
        )
    }
    turns_rwkv = parse_dialogue_record(rwkv_row)
    assert len(turns_rwkv) == 2
    assert "O(1)" in turns_rwkv[0].think_text
    assert "<think>" not in turns_rwkv[0].assistant_text

    segs = adapt_dialogue_to_always_on_segments(turns_rwkv, asm, seed=3)
    assert validate_trajectory(segs) == []
    assert audit_silent_think_masks(segs) == []
    joined = "".join(s.text for s in segs)
    assert "<abort" not in joined
    assert "<env " in joined
    assert "<input " in joined
    assert "<tool>" in joined

    rl_rec = adapt_dialogue_to_rl_prompt_record(turns_rwkv, seed=3)
    assert rl_rec is not None
    assert len(rl_rec["history"]) == 1
    assert rl_rec["final_input"] == "那适合一直常驻运行吗？"

    # 2. OpenAI messages
    assert len(parse_dialogue_record({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})) == 1
    # 3. ShareGPT conversations
    assert len(parse_dialogue_record({"conversations": [{"from": "human", "value": "在吗"}, {"from": "gpt", "value": "在的"}]})) == 1
    # 4. Alpaca instruction/output
    assert len(parse_dialogue_record({"instruction": "翻译", "input": "hello", "output": "你好"})) == 1


def test_adapt_rwkv_corpus_cli_jsonl_and_dry_run(tmp_path: Path) -> None:
    in_jsonl = tmp_path / "rwkv_raw.jsonl"
    in_jsonl.write_text(
        json.dumps({"text": "User: 今天晚饭吃什么好？\n\nAssistant: 可以煮一碗番茄鸡蛋面，清淡又快。"}, ensure_ascii=False)
        + "\n"
        + json.dumps({"messages": [{"role": "user", "content": "推荐一本入门书"}, {"role": "assistant", "content": "《编码》很适合从零理解计算机。"}]}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "adapted"
    rc = adapt_main(
        [
            "--input-jsonl",
            str(in_jsonl),
            "--output-dir",
            str(out_dir),
            "--vocab-path",
            str(VOCAB),
            "--max-samples",
            "10",
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["adapted_count"] == 2
    assert manifest["silent_think_mask_leaks"] == 0

    dry_dir = tmp_path / "dry"
    assert adapt_main(["--output-dir", str(dry_dir), "--vocab-path", str(VOCAB), "--dry-run"]) == 0


def test_executive_and_live_runtime_disable_abort_injection_by_default(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)
    long_tool = tok.encode("</think><tool>" + ("很长的话" * 20))
    worker = MockWorker(scripted_tokens=long_tool)

    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=StateManager(worker.snapshot(worker.initial_state()).version),
        parser=StreamParser(tok),
        bus=InputBus(),
        env_agg=EnvAggregator(0.0),
        outbox=Outbox(min_interval_s=0.0),
        monitor=ImmunityMonitor(),
        ladder=ImmunityLadder(),
        max_tool_tokens=3,
        allow_abort_injection=False,
    )
    ex.boot("自然对话", now=0.0)
    for i in range(1, 25):
        info = ex.tick_once(now=i * 0.05)
        assert info["aborted"] is False

    rt = AlwaysOnLiveRuntime(worker=worker, tokenizer=tok, log_dir=tmp_path)
    assert rt.allow_abort_injection is False
    assert rt.executive.allow_abort_injection is False
