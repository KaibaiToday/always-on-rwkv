"""Tests for explicit system prompt, temporal/boundary synthesis, quota guard, and S0/O4 eval."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from always_on.core.assembler import StreamAssembler
from always_on.core.protocol import DEFAULT_SYSTEM_PROMPT
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.immunity.monitor import compute_rep4, compute_think_leak
from always_on.train.llm_synth import QuotaExhaustedError, is_quota_error
from always_on.train.synth import validate_trajectory
from always_on.train.temporal_synth import (
    generate_fallback_temporal_specs,
    temporal_spec_to_segments,
)
from scripts.cloud_grpo_rollout import main as grpo_main
from scripts.eval_s0_and_o4 import main as eval_s0_o4_main

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_default_system_prompt_explicitizes_env_vs_input() -> None:
    assert "<env" in DEFAULT_SYSTEM_PROMPT
    assert "<input" in DEFAULT_SYSTEM_PROMPT
    assert "系统时钟心跳" in DEFAULT_SYSTEM_PROMPT
    assert "保持沉默" in DEFAULT_SYSTEM_PROMPT


def test_quota_error_detection() -> None:
    assert is_quota_error(429, "rate limit exceeded") is True
    assert is_quota_error(402, "insufficient balance") is True
    assert is_quota_error(400, "您的额度已耗尽") is True
    assert is_quota_error(200, "ok") is False
    err = QuotaExhaustedError("quota exhausted")
    assert isinstance(err, RuntimeError)


def test_temporal_synth_all_categories_validate_i1_to_i8() -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)
    for cat in ("temporal_causal", "env_input_boundary", "no_recall_honesty"):
        specs = generate_fallback_temporal_specs(cat, 2, seed=10)
        for idx, spec in enumerate(specs):
            segs = temporal_spec_to_segments(cat, spec, asm, seed=idx)
            assert validate_trajectory(segs) == []


def test_eval_s0_and_o4_dry_run_and_grpo_dry_run(tmp_path: Path) -> None:
    s0_out = tmp_path / "s0_o4.json"
    rc = eval_s0_o4_main(
        [
            "--config",
            str(ROOT / "configs" / "train_lora_t4.yaml"),
            "--long-steps",
            "32",
            "--dry-run",
            "--json-out",
            str(s0_out),
        ]
    )
    assert rc == 0
    payload = json.loads(s0_out.read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    assert payload["temporal_boundary_probes"]["pass_rate"] == 1.0
    assert payload["o4_memory_gate"]["o4_decision"] == "STAY_L1_L2"
    assert payload["release_gates_10_4"]["passed"] is True

    grpo_out = tmp_path / "grpo.json"
    rc_g = grpo_main(
        [
            "--config",
            str(ROOT / "configs" / "train_lora_t4.yaml"),
            "--output-dir",
            str(tmp_path / "grpo_dir"),
            "--dry-run",
            "--json-out",
            str(grpo_out),
        ]
    )
    assert rc_g == 0
    assert json.loads(grpo_out.read_text(encoding="utf-8"))["dry_run"] is True
    assert compute_rep4([1, 2, 3, 4, 1, 2, 3, 4]) > 0.0
    assert compute_think_leak("让我想想") == 1.0
    assert compute_think_leak("好的，已记下。") == 0.0

    # Canonical rollout segment reconstruction must satisfy I1-I8
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)
    segs = [
        asm.render_preamble(goal="测试"),
        asm.render_think_body("思考中。", forced_close=False),
        asm.render_tool("好的。"),
    ]
    assert validate_trajectory(segs) == []
