"""Tests for LLM Magpie corpus synthesis, hiyo-gpt blocklist, and --dataset-path SFT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.train.dataset import build_training_sample, export_samples_jsonl
from always_on.train.llm_synth import (
    parse_llm_json_array,
    spec_to_segments,
    validate_model_id,
)
from always_on.train.lora_sft import run_lora_sft_training
from always_on.train.sft_trainer import SFTBatch
from always_on.train.synth import validate_trajectory

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_validate_model_id_blocks_hiyo_gpt() -> None:
    for blocked in ("hiyo-gpt/gpt-6-sol", "hiyo-gpt/gpt-6.3-astra", "HIYO-GPT/foo"):
        with pytest.raises(ValueError, match="disabled by policy"):
            validate_model_id(blocked)

    assert validate_model_id("ali/qwen4-max") == "ali/qwen4-max"
    assert validate_model_id("qoder-cn/dfmodel") == "qoder-cn/dfmodel"


def test_parse_llm_json_array_and_spec_to_segments() -> None:
    raw = '```json\n[{"goal": "测试目标", "pre_think": "观察", "user_text": "你好<env/>", "reply_think": "简短回答", "tool_reply": "你好！"}]\n```'
    specs = parse_llm_json_array(raw)
    assert len(specs) == 1

    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)

    segs_t1 = spec_to_segments("T1", specs[0], asm, seed=1)
    assert validate_trajectory(segs_t1) == []

    segs_t2 = spec_to_segments(
        "T2",
        {
            "goal": "打断测试",
            "full_thought": "我正在分析刚才用户提到的数据库慢查询原因",
            "interrupt_text": "先看线上报警",
            "recovery_think": "吸收新要求：先看线上报警。",
            "tool_reply": "收到，优先查看线上报警。",
        },
        asm,
        seed=2,
    )
    assert validate_trajectory(segs_t2) == []

    segs_t4 = spec_to_segments(
        "T4",
        {
            "goal": "记忆固化",
            "pre_memo_think": "整理当前进展",
            "memo": {"目标": "完成微调", "进展": "S1完成", "待办": "S2", "用户": "偏好简洁"},
            "post_reset_think": "继续推进 S2。",
        },
        asm,
        seed=4,
    )
    assert validate_trajectory(segs_t4) == []

    segs_t5 = spec_to_segments(
        "T5",
        {
            "mode": "hit",
            "goal": "日程提醒",
            "fact_text": "明天早上九点面试",
            "query_kw": "面试",
            "user_text": "我明天几点面试？",
            "reply_think": "检索命中了明天早上九点面试。",
            "tool_reply": "你明天早上九点有面试。",
        },
        asm,
        seed=5,
    )
    assert validate_trajectory(segs_t5) == []


def test_run_lora_sft_with_external_dataset_path(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)
    segs = spec_to_segments(
        "T1",
        {
            "goal": "外部语料测试",
            "pre_think": "观察",
            "user_text": "帮我记下周三交周报",
            "reply_think": "记下周三交周报",
            "tool_reply": "好的，已记下周三提醒你交周报。",
        },
        asm,
        seed=0,
    )
    ds_path = tmp_path / "ext_s1.jsonl"
    export_samples_jsonl([build_training_sample("ext_0", "T1", segs)], ds_path)

    class _FakeBackend:
        def train_step(self, batch: SFTBatch, *, lr: float, step_idx: int) -> float:
            return 0.5

        def flush(self) -> bool:
            return True

        def save_checkpoint(self, ckpt_dir: Path, step: int, meta: dict[str, Any]) -> None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (ckpt_dir / "trainer_state.json").write_text(json.dumps({"step": step, **meta}), encoding="utf-8")

    res = run_lora_sft_training(
        train_config_path=ROOT / "configs" / "train_lora_l4.yaml",
        stage="S1",
        output_dir=tmp_path / "out",
        dataset_path=ds_path,
        dry_run=False,
        backend=_FakeBackend(),
    )
    assert res["manifest"]["sample_count"] == 1
    assert res["manifest"]["dataset_path"] == str(ds_path)
    assert res["steps_completed"] == 2
