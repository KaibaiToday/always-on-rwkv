"""Tests for silent </think> loss masks, unified stop boundary, dataset repair, and balanced GRPO specs."""

from __future__ import annotations

import json
from pathlib import Path

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.parser import should_stop_generation
from always_on.runtime.worker import MockWorker
from always_on.train.grpo_raft_engine import build_live_rollout_specs
from always_on.train.llm_synth import spec_to_segments
from always_on.train.synth import audit_silent_think_masks, synthesize_trajectory
from always_on.train.temporal_synth import (
    generate_fallback_temporal_specs,
    temporal_spec_to_segments,
)
from scripts.eval_s0_and_o4 import _run_prompt_with_worker
from scripts.repair_silence_masks import (
    count_unmasked_silent_think_close,
    repair_jsonl_silent_think_masks,
)

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_all_synthesizers_enforce_silent_think_forced_close() -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)

    for task in ("T1", "T2", "T3", "T4", "T5"):
        for seed in range(6):
            segs = synthesize_trajectory(task, asm, seed=seed)  # type: ignore[arg-type]
            assert audit_silent_think_masks(segs) == []

    for cat in ("temporal_causal", "env_input_boundary", "no_recall_honesty"):
        specs = generate_fallback_temporal_specs(cat, 2, seed=20)
        for idx, spec in enumerate(specs):
            segs = temporal_spec_to_segments(cat, spec, asm, seed=idx)
            assert audit_silent_think_masks(segs) == []

    llm_t1 = spec_to_segments(
        "T1",
        {
            "goal": "测试",
            "pre_think": "先观察。",
            "user_text": "你好",
            "reply_think": "打招呼。",
            "tool_reply": "你好！",
        },
        asm,
    )
    assert audit_silent_think_masks(llm_t1) == []

    llm_t3 = spec_to_segments(
        "T3",
        {
            "goal": "测试",
            "idle_think": "保持沉默。",
            "user_text": "在吗",
            "reply_think": "简短回答。",
            "tool_reply": "在。",
            "rate_limited_think": "冷静等待。",
        },
        asm,
    )
    assert audit_silent_think_masks(llm_t3) == []


def test_should_stop_generation_handles_silent_and_atomic_paths() -> None:
    assert should_stop_generation("思考。</think><tool>你好</tool>") == (True, "tool_closed")
    assert should_stop_generation("固化。</think><memo>目标: x</memo>") == (True, "memo_closed")
    assert should_stop_generation("只观察不说话。") == (False, "continue")
    assert should_stop_generation("思考中。</think><tool>未完") == (False, "in_atomic")
    assert should_stop_generation("思考。</think>\n<tool>回复") == (False, "in_atomic")
    assert should_stop_generation("思考。</think>\n\n") == (True, "silent_after_think")
    assert should_stop_generation("思考中。</think><to") == (False, "continue")
    assert should_stop_generation("保持沉默。</think>\n继续自言自语") == (True, "silent_after_think")
    assert should_stop_generation("保持沉默。</think>" + (" " * 10)) == (True, "silent_after_think")


def test_run_prompt_with_worker_stops_immediately_on_silent_after_think() -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)
    scripted = tok.encode("无需提醒。</think>\n忽略") + [1] * 40
    worker = MockWorker(scripted_tokens=scripted)
    out = _run_prompt_with_worker(worker, tok, [asm.open_think()], max_tokens=64)
    assert out["tool_outputs"] == []
    assert out["generated_tokens"] < 20


def test_repair_jsonl_and_verify_repaired_datasets(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)

    # Deliberately create a sample with unmasked silent </think>
    seg_silent = asm.render_think_body("安静等待。", forced_close=False)
    seg_speak_th = asm.render_think_body("准备回答。", forced_close=False)
    seg_speak_tl = asm.render_tool("好的。")
    ids = list(seg_silent.token_ids + seg_speak_th.token_ids + seg_speak_tl.token_ids)
    mask = list(seg_silent.loss_mask + seg_speak_th.loss_mask + seg_speak_tl.loss_mask)
    labels = [tid if m else -100 for tid, m in zip(ids, mask)]

    src = tmp_path / "dirty.jsonl"
    dst = tmp_path / "clean.jsonl"
    src.write_text(
        json.dumps({"sample_id": "d0", "task_type": "T3", "input_ids": ids, "labels": labels, "loss_mask": mask}) + "\n",
        encoding="utf-8",
    )
    rep = repair_jsonl_silent_think_masks(src, dst, tok)
    assert rep["samples_modified"] == 1
    assert rep["spans_repaired"] == 1

    cleaned = json.loads(dst.read_text(encoding="utf-8").strip())
    assert count_unmasked_silent_think_close(cleaned["input_ids"], cleaned["loss_mask"], tok) == 0

    for corpus_path in (
        ROOT / "datasets" / "temporal_v2" / "mixed_s3_train.jsonl",
        ROOT / "datasets" / "temporal_v3" / "mixed_s3_train.jsonl",
    ):
        for ln in corpus_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            assert count_unmasked_silent_think_close(rec["input_ids"], rec["loss_mask"], tok) == 0


def test_build_live_rollout_specs_is_balanced_50_50() -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)
    specs = build_live_rollout_specs(asm, round_idx=0, batch_size=8)
    assert len(specs) == 8
    silent_n = sum(1 for s in specs if s["expect_silent"])
    assert silent_n == 4
