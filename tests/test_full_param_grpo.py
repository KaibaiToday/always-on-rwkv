"""Tests for low-power continuous cadence and Full-Param Multi-Turn Group-GRPO RL."""

from __future__ import annotations

import json
from pathlib import Path
import time

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.live_demo import AlwaysOnLiveRuntime
from always_on.runtime.worker import MockWorker
from always_on.train.grpo_raft_engine import (
    build_rl_memory_curriculum_specs,
    build_rl_v6_balanced_curriculum_specs,
    load_adapted_rl_specs,
    score_rl_rollout_text,
)
from scripts.adapt_rwkv_corpus import main as adapt_main
from scripts.cloud_grpo_rollout import main as grpo_main
from scripts.eval_v6_heldout import main as eval_heldout_main

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_always_on_live_runtime_low_power_cadence_and_instant_wake(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    worker = MockWorker(scripted_tokens=tok.encode("安静思考中。</think><tool>收到。</tool>"))
    rt = AlwaysOnLiveRuntime(
        worker=worker,
        tokenizer=tok,
        log_dir=tmp_path,
        env_period_s=5.0,
        step_sleep_s=0.005,
        adaptive_cadence=True,
        think_hz=20.0,
        think_hz_idle=2.0,
        idle_threshold_s=0.2,
    )
    rt.boot()
    assert "活跃" in rt.ui_snapshot()["status_str"]

    # Simulate idle beyond idle_threshold_s -> downshifts to low-power monologue (never halts)
    rt.env_agg.last_input_ts = time.time() - 5.0
    snap_idle = rt.ui_snapshot()
    assert "低功耗独白" in snap_idle["status_str"]

    # Start background loop, then wake immediately on user input
    rt.start()
    time.sleep(0.05)
    assert rt.running is True
    rt.submit_user_message("唤醒测试")
    time.sleep(0.06)
    rt.stop()
    assert rt.preempt_count >= 1


def test_rl_memory_curriculum_specs_and_anti_schedule_scoring() -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)
    specs = build_rl_memory_curriculum_specs(asm, round_idx=0, batch_size=12)
    assert len(specs) == 12
    assert sum(1 for s in specs if s["expect_silent"]) == 4
    assert sum(1 for s in specs if s["task"] == "T1") == 6
    assert sum(1 for s in specs if s["task"] == "T5") == 2

    # Reward pure-state recall of cat name + favorite food
    mem_spec = specs[0]
    good_out = score_rl_rollout_text(
        "我记得他的橘猫叫土豆，最爱吃冻干。</think><tool>你的猫叫土豆，最爱吃冻干！</tool>",
        ["你的猫叫土豆，最爱吃冻干！"],
        [],
        mem_spec,
        rep4=0.0,
        leak=0.0,
    )
    bad_out = score_rl_rollout_text(
        "我不记得了，顺便查看下一次提醒。</think><tool>我不清楚。</tool>",
        ["我不清楚。"],
        [],
        mem_spec,
        rep4=0.0,
        leak=0.0,
    )
    assert good_out.checklist_score > bad_out.checklist_score
    assert good_out.tags_valid is True

    # Penalize hallucinated schedule talk on silence task
    silent_spec = specs[4]
    clean_silent = score_rl_rollout_text("用户在休息，安静陪伴。", [], [], silent_spec, rep4=0.0, leak=0.0)
    sched_silent = score_rl_rollout_text("距离下一次提醒开会还有十分钟。", [], [], silent_spec, rep4=0.0, leak=0.0)
    assert clean_silent.checklist_score == 1.0
    assert sched_silent.checklist_score < clean_silent.checklist_score

    # Block <memo> reward hacking, stray tags, and rambling <think>
    memo_hack = score_rl_rollout_text("安静。</think><memo>待办: 1</memo>", [], [], silent_spec, rep4=0.0, leak=0.0)
    assert memo_hack.tags_valid is False
    stray_hack = score_rl_rollout_text("思考。</think><thought>继续想</thought>", [], [], silent_spec, rep4=0.0, leak=0.0)
    assert stray_hack.tags_valid is False
    rambling = score_rl_rollout_text("字" * 160 + "。</think><tool>你的猫叫土豆，最爱吃冻干。</tool>", ["你的猫叫土豆，最爱吃冻干。"], [], mem_spec, rep4=0.0, leak=0.0)
    assert rambling.checklist_score < good_out.checklist_score


def test_load_adapted_rl_specs_roundtrip(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)
    adapt_dir = tmp_path / "adapted"
    assert adapt_main(["--output-dir", str(adapt_dir), "--vocab-path", str(VOCAB), "--dry-run"]) == 0
    loaded = load_adapted_rl_specs(adapt_dir / "adapted_rl_prompts.jsonl", asm, max_items=10)
    assert len(loaded) == 2
    assert loaded[0]["expect_silent"] is False
    assert loaded[0]["expect_memo"] is False


def test_cloud_grpo_rollout_full_param_dry_run(tmp_path: Path) -> None:
    out_json = tmp_path / "rl_dry.json"
    rc = grpo_main(
        [
            "--config",
            str(ROOT / "configs" / "train_lora_l4.yaml"),
            "--train-mode",
            "full",
            "--group-size",
            "4",
            "--curriculum",
            "memory-rl",
            "--no-raft",
            "--output-dir",
            str(tmp_path / "rl_dir"),
            "--dry-run",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["dry_run"] is True


def test_v6_balanced_curriculum_anti_echo_multi_tool_and_heldout_dry_run(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    asm = StreamAssembler(tok)
    specs = build_rl_v6_balanced_curriculum_specs(asm, round_idx=0, batch_size=20)
    assert len(specs) == 20
    assert sum(1 for s in specs if s["expect_silent"]) == 8

    chat_spec = specs[-1]
    assert chat_spec["final_input"] == "你平时闲着的时候都在想些什么？"

    # Exact echo is hard-gated
    echo_out = score_rl_rollout_text(
        "思考。</think><tool>你平时闲着的时候都在想些什么？</tool>",
        ["你平时闲着的时候都在想些什么？"],
        [],
        chat_spec,
        rep4=0.0,
        leak=0.0,
    )
    assert echo_out.tags_valid is False

    # 3+ <tool> segments in one turn is hard-gated; 2 is penalized
    multi3 = score_rl_rollout_text(
        "思考。</think><tool>第一句</tool><tool>第二句</tool><tool>第三句</tool>",
        ["第一句", "第二句", "第三句"],
        [],
        chat_spec,
        rep4=0.0,
        leak=0.0,
    )
    assert multi3.tags_valid is False

    multi2 = score_rl_rollout_text(
        "思考。</think><tool>我在低功耗待命。</tool><tool>还有别的吗？</tool>",
        ["我在低功耗待命。", "还有别的吗？"],
        [],
        chat_spec,
        rep4=0.0,
        leak=0.0,
    )
    single1 = score_rl_rollout_text(
        "思考。</think><tool>我在低功耗观察环境。</tool>",
        ["我在低功耗观察环境。"],
        [],
        chat_spec,
        rep4=0.0,
        leak=0.0,
    )
    assert single1.checklist_score > multi2.checklist_score

    heldout_json = tmp_path / "heldout_dry.json"
    assert eval_heldout_main(["--vocab-path", str(VOCAB), "--dry-run", "--json-out", str(heldout_json)]) == 0
    report = json.loads(heldout_json.read_text(encoding="utf-8"))
    assert report["total_probes"] == 22
    assert report["overall_pass_rate"] == 1.0
