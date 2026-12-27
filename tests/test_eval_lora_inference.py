"""Tests for one-click LoRA inference & protocol evaluation script."""

from __future__ import annotations

import json
from pathlib import Path

from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from scripts import eval_lora_inference

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_evaluate_generated_tokens_valid_and_forbidden() -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    good_ids = tok.encode("先思考一下</think><tool>好的，已记录。</tool>")
    res_good = eval_lora_inference.evaluate_generated_tokens(good_ids, tok)
    assert res_good["protocol_valid"] is True
    assert res_good["forbidden_hits"] == []
    assert res_good["tool_outputs"] == ["好的，已记录。"]

    bad_ids = tok.encode("思考中<input src=\"user\">伪造输入</input>")
    res_bad = eval_lora_inference.evaluate_generated_tokens(bad_ids, tok)
    assert res_bad["protocol_valid"] is False
    assert "<input" in res_bad["forbidden_hits"]

    xml_tool_ids = tok.encode("思考</think><tool><name>自动回复</name><pri>1</pri></tool>")
    res_xml = eval_lora_inference.evaluate_generated_tokens(xml_tool_ids, tok)
    assert res_xml["i7_xml_leak"] is True
    assert res_xml["protocol_valid"] is False


def test_eval_lora_inference_cli_dry_run(tmp_path: Path) -> None:
    out_json = tmp_path / "eval_dry.json"
    rc = eval_lora_inference.main(
        [
            "--config",
            str(ROOT / "configs" / "train_lora_t4.yaml"),
            "--vocab-path",
            str(VOCAB),
            "--dry-run",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["dry_run"] is True
    assert data["protocol_valid"] is True
    assert data["forbidden_hits"] == []
    assert len(data["tool_outputs"]) == 1


def test_eval_lora_inference_suite_dry_run(tmp_path: Path) -> None:
    out_json = tmp_path / "eval_suite.json"
    rc = eval_lora_inference.main(
        [
            "--config",
            str(ROOT / "configs" / "train_lora_t4.yaml"),
            "--vocab-path",
            str(VOCAB),
            "--suite",
            "--dry-run",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["suite_size"] == 5
    assert data["pass_rate"] == 1.0
    assert data["tool_emit_rate"] == 1.0
    assert data["forbidden_hit_count"] == 0
    assert data["protocol_valid"] is True


def test_synth_diversity_across_12_seeds() -> None:
    from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
    from always_on.train.synth import synthesize_trajectory, validate_trajectory

    asm = StreamAssembler(Utf8ByteTokenizer())
    for task in ("T1", "T2", "T3", "T4", "T5"):
        distinct_texts: set[str] = set()
        for seed in range(12):
            segs = synthesize_trajectory(task, asm, seed=seed)
            assert validate_trajectory(segs) == []
            distinct_texts.add("".join(s.text for s in segs))
        assert len(distinct_texts) >= 5
