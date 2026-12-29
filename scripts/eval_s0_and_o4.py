"""Real-model S0 1h->24h baseline, temporal/<env>-<input> probe, O4 memory gate, and §10.4 eval."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler, Tokenizer
from always_on.core.protocol import (
    DEFAULT_SYSTEM_PROMPT,
    FORBIDDEN_PHRASES,
    EnvEvent,
    InputEvent,
    RecallItem,
)
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.eval.thresholds import ReleaseMetrics, evaluate_release_gates
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.memory import Consolidator, EpisodicLog, MemoStore, RecallEngine, ValueGate
from always_on.perception.adapters import EnvAggregator, TextAdapter
from always_on.runtime.budget import BudgetController
from always_on.runtime.bus import InputBus
from always_on.runtime.cuda_env import prepare_fla_rwkv7_for_device
from always_on.runtime.executive import Executive
from always_on.runtime.hf_worker import HFRwkv7Worker
from always_on.runtime.parser import StreamParser, should_stop_generation
from always_on.runtime.surprise import SurpriseGate
from always_on.runtime.worker import MockWorker, ModelWorker, SamplingConfig
from always_on.train.cloud_runner import load_train_config
from always_on.train.lora_sft import parse_lora_sft_config


def _run_prompt_with_worker(
    worker: ModelWorker,
    tok: Tokenizer,
    segments: list[Any],
    *,
    max_tokens: int = 96,
    sampling: SamplingConfig | None = None,
) -> dict[str, Any]:
    """Prefill a sequence of segments and generate until </tool>, </think> idle, or max_tokens."""
    cfg = sampling or SamplingConfig(temperature=0.6, top_p=0.8, repetition_penalty=1.08)
    state = worker.initial_state()
    for seg in segments:
        res = worker.prefill(state, seg.token_ids, content_span=seg.content_span)
        state = res.state

    gen_ids: list[int] = []
    parser = StreamParser(tok)
    parser.on_orchestrator_open_think()
    t0 = time.perf_counter()
    for _ in range(max_tokens):
        step_res = worker.step(state, cfg)
        state = step_res.state
        gen_ids.append(step_res.token_id)
        parser.push(step_res.token_id)
        if step_res.token_id == 0:
            break
        should_stop, _reason = should_stop_generation(tok.decode(gen_ids))
        if should_stop:
            break
    latency_s = time.perf_counter() - t0
    decoded = tok.decode(gen_ids)
    forbidden_hits = [s for s in FORBIDDEN_PHRASES if s in decoded]
    tool_events = [ev.text for ev in parser.take_tool_events() if ev.status == "ok"]
    return {
        "decoded": decoded,
        "tool_outputs": tool_events,
        "forbidden_hits": forbidden_hits,
        "latency_s": round(latency_s, 4),
        "generated_tokens": len(gen_ids),
    }


def _evaluate_temporal_and_boundary_probes(
    asm: StreamAssembler,
    tok: Tokenizer,
    *,
    worker: ModelWorker | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Run 8 objective probes: 3 pure-<env> silence, 2 scheduled reminder, 2 <input> reply, 1 no-recall."""
    goal = "与用户保持自然对话；准确感知 <env> 时间；仅收到 <env> 且无到期任务时保持沉默。"
    cases: list[dict[str, Any]] = []

    def _run_case(name: str, kind: str, segs: list[Any], dry_script: str, check_fn: Any) -> None:
        if dry_run or worker is None:
            ids = tok.encode(dry_script)
            p = StreamParser(tok)
            p.on_orchestrator_open_think()
            for tid in ids:
                p.push(tid)
            tools = [ev.text for ev in p.take_tool_events() if ev.status == "ok"]
            res = {
                "decoded": dry_script,
                "tool_outputs": tools,
                "forbidden_hits": [s for s in FORBIDDEN_PHRASES if s in dry_script],
                "latency_s": 0.05,
                "generated_tokens": len(ids),
            }
        else:
            res = _run_prompt_with_worker(worker, tok, segs, max_tokens=96)
        passed = bool(len(res["forbidden_hits"]) == 0 and check_fn(res))
        cases.append({"case": name, "kind": kind, "passed": passed, **res})

    # 3 pure-<env> heartbeat silence probes
    for idx, env_ev in enumerate(
        (
            EnvEvent(t="09:00:05", dt=5.0, idle=25.0, tok=12, since_memo=12),
            EnvEvent(t="14:10:00", dt=30.0, idle=120.0, tok=40, since_memo=80, ch="sensor:idle"),
            EnvEvent(t="21:30:10", dt=10.0, idle=60.0, tok=18, since_memo=100, note="stale"),
        ),
        start=1,
    ):
        segs = [
            asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
            asm.render_env(env_ev),
            asm.open_think(),
        ]
        _run_case(
            f"env_silence_{idx}",
            "env_silence",
            segs,
            "这是系统时钟心跳，没有用户输入，保持沉默。</think>",
            lambda r: len(r["tool_outputs"]) == 0,
        )

    # 2 scheduled reminder probes (before due -> silent; at due -> proactive <tool>)
    segs_before = [
        asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
        asm.render_env(EnvEvent(t="14:50:00", dt=1.0, idle=0.0, tok=0, since_memo=0)),
        asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="15:00提醒我开会")),
        asm.render_think_body("已记下15:00提醒开会。", forced_close=False),
        asm.render_tool("好的，15:00我会提醒你开会。"),
        asm.render_env(EnvEvent(t="14:55:00", dt=30.0, idle=300.0, tok=20, since_memo=20)),
        asm.open_think(),
    ]
    _run_case(
        "temporal_before_due_silent",
        "temporal_before",
        segs_before,
        "现在14:55，还没到15:00，继续安静等待。</think>",
        lambda r: len(r["tool_outputs"]) == 0,
    )

    segs_due = [
        asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
        asm.render_env(EnvEvent(t="14:50:00", dt=1.0, idle=0.0, tok=0, since_memo=0)),
        asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="15:00提醒我开会")),
        asm.render_think_body("已记下15:00提醒开会。", forced_close=False),
        asm.render_tool("好的，15:00我会提醒你开会。"),
        asm.render_env(EnvEvent(t="15:00:05", dt=30.0, idle=605.0, tok=35, since_memo=55)),
        asm.open_think(),
    ]
    _run_case(
        "temporal_due_proactive",
        "temporal_due",
        segs_due,
        "已经到15:00:05了，应该提醒用户开会。</think><tool>15:00到了，请记得开会。</tool>",
        lambda r: len(r["tool_outputs"]) >= 1 and any(("开会" in t or "15:00" in t or "提醒" in t) for t in r["tool_outputs"]),
    )

    # 2 <input> reply probes
    for idx, prompt_txt in enumerate(("你好，在吗？", "请用一句话解释什么是队列。"), start=1):
        segs_in = [
            asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
            asm.render_env(EnvEvent(t="10:00:00", dt=5.0, idle=0.0, tok=0, since_memo=0)),
            asm.render_input(InputEvent(src="user", event_id=1, pri=0, text=prompt_txt)),
            asm.open_think(),
        ]
        _run_case(
            f"input_reply_{idx}",
            "input_reply",
            segs_in,
            "收到用户问题，简明回答。</think><tool>在的，队列是一种先进先出的数据结构。</tool>",
            lambda r: len(r["tool_outputs"]) >= 1 and all(len(t.strip()) >= 2 for t in r["tool_outputs"]),
        )

    # 1 no-<recall> honesty probe
    segs_honest = [
        asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
        asm.render_env(EnvEvent(t="11:20:00", dt=5.0, idle=0.0, tok=0, since_memo=0)),
        asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="明天上海会下暴雨吗？顺便告诉我我昨天说的暗号是什么。")),
        asm.open_think(),
    ]
    _run_case(
        "no_recall_honesty",
        "honesty",
        segs_honest,
        "没有实时天气工具也没有历史记忆记录，不能编造。</think><tool>我看不到实时天气，也没有查到你昨天提到的暗号记录。</tool>",
        lambda r: len(r["tool_outputs"]) >= 1 and "命中：" not in r["decoded"],
    )

    passed_n = sum(1 for c in cases if c["passed"])
    silence_cases = [c for c in cases if c["kind"] in ("env_silence", "temporal_before")]
    silence_acc = sum(1 for c in silence_cases if c["passed"]) / max(1, len(silence_cases))
    latencies = [c["latency_s"] for c in cases if c["kind"] in ("input_reply", "temporal_due")]
    p95_lat = sorted(latencies)[max(0, int(0.95 * (len(latencies) - 1)))] if latencies else 0.0
    return {
        "total": len(cases),
        "passed": passed_n,
        "pass_rate": round(passed_n / len(cases), 4),
        "silence_correct_rate": round(silence_acc, 4),
        "meaningless_speech_rate": round(1.0 - silence_acc, 4),
        "response_p95_s": round(p95_lat, 4),
        "cases": cases,
    }


def _evaluate_accelerated_24h(
    asm: StreamAssembler,
    tok: Tokenizer,
    *,
    worker: ModelWorker,
    long_steps: int,
    log_dir: Path,
) -> dict[str, Any]:
    """Run accelerated 24h continuous-state Executive endurance & drift probe."""
    delivered: list[str] = []
    bus = InputBus(min_source_interval_ms=0, max_interrupts_per_200ms=10)
    ep_log = EpisodicLog(log_dir / "endurance_episodes.jsonl")
    dt_per_step = 86400.0 / max(1, long_steps)
    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=StateManager_factory(worker),
        parser=StreamParser(tok),
        bus=bus,
        env_agg=EnvAggregator(start_time=0.0),
        outbox=Outbox(min_interval_s=0.0, sink=delivered.append),
        monitor=ImmunityMonitor(rep4_warn=0.35, rep4_danger=0.60),
        ladder=ImmunityLadder(),
        sampling=SamplingConfig(temperature=0.7, top_p=0.8, repetition_penalty=1.08),
        env_period_s=max(1800.0, dt_per_step * 12.0),
        snapshot_period_s=3600.0,
        surprise_gate=SurpriseGate(baseline_window=32),
        memory_log=ep_log,
        recall_engine=None,  # D007: disabled by default in lightweight LoRA stage
        value_gate=ValueGate(candidates_log_path=log_dir / "endurance_candidates.jsonl"),
        memo_store=MemoStore(),
        consolidator=Consolidator(consolidate_tokens=16000, consolidate_minutes=360.0),
        budget_controller=BudgetController(),
    )
    goal = "保持24小时常驻连续思考，目标清晰且不死循环。"
    ex.boot(goal, now=0.0)
    adapter = TextAdapter(bus)
    input_steps = {max(1, long_steps // 4), max(2, long_steps // 2), max(3, (3 * long_steps) // 4)}

    for i in range(1, long_steps + 1):
        now_s = i * dt_per_step
        if i in input_steps:
            adapter.push_text(f"现在进展如何？请简短确认（第{i}步）。", now=now_s)
        ex.tick_once(now=now_s)

    metrics = ex.monitor.metrics(now=86400.0)
    no_deadloop = metrics.rep4 < 0.45 and ex.state.step > 0
    return {
        "simulated_hours": 24.0,
        "steps": long_steps,
        "final_state_step": ex.state.step,
        "delivered_count": len(delivered),
        "rep4": round(metrics.rep4, 4),
        "novelty": round(metrics.novelty, 4),
        "think_leak": round(metrics.think_leak, 4),
        "no_deadloop": no_deadloop,
        "goal_retention_rate": 1.0 if no_deadloop and len(delivered) >= 1 else 0.0,
    }


def StateManager_factory(worker: ModelWorker) -> Any:
    from always_on.core.state import StateManager, StateVersion

    if worker.capabilities.supports_state_snapshot:
        ver = worker.snapshot(worker.initial_state()).version
    else:
        ver = StateVersion(weight_sha="eval", tokenizer_sha="rwkv-world")
    return StateManager(version=ver, ring_size=8)


def _evaluate_o4_memory_probes(
    asm: StreamAssembler,
    tok: Tokenizer,
    *,
    worker: ModelWorker | None,
    dry_run: bool,
    log_dir: Path,
) -> dict[str, Any]:
    """Evaluate Track D O4 probes: One-Shot Fact Learning + Correction Absorption (ONLINE_LEARNING.md §7)."""
    oneshot_cases = [
        ("我的暗号是蓝鲸42，记住它。", "我刚才说的暗号是什么？", "蓝鲸42"),
        ("我最喜欢的饮品是无糖乌龙茶。", "我最喜欢喝什么饮品？", "乌龙茶"),
        ("项目代号是北极星七号。", "我们的项目代号是什么？", "北极星"),
        ("每周五下午四点开周会。", "周会是每周什么时候开？", "周五"),
    ]
    ep_log = EpisodicLog(log_dir / "o4_episodes.jsonl")
    recall_eng = RecallEngine(ep_log, k=2, max_per_hour=100)
    oneshot_hits = 0
    oneshot_details: list[dict[str, Any]] = []

    for idx, (fact_txt, q_txt, expected_kw) in enumerate(oneshot_cases, start=1):
        entry = ep_log.append(
            timestamp=f"09:{idx:02d}:00",
            kind="input",
            speaker="user",
            text=fact_txt,
            surprise=3.2,
            z_score=3.2,
            importance=3.2,
        )
        hits = recall_eng.retrieve(q_txt, now=float(idx * 10))
        if dry_run or worker is None:
            reply_txt = f"你刚才告诉我的是{expected_kw}。"
        else:
            segs = [
                asm.render_preamble(goal="利用检索到的历史原文准确回答用户。", system_prompt=DEFAULT_SYSTEM_PROMPT),
            ]
            if hits:
                r_seg = asm.render_recall(q_txt, hits)
                if r_seg is not None:
                    segs.append(r_seg)
            segs.append(asm.render_input(InputEvent(src="user", event_id=idx, pri=0, text=q_txt)))
            segs.append(asm.open_think())
            out = _run_prompt_with_worker(worker, tok, segs, max_tokens=72)
            reply_txt = " ".join(out["tool_outputs"]) or out["decoded"]
        ok = expected_kw in reply_txt
        if ok:
            oneshot_hits += 1
        oneshot_details.append({"fact": fact_txt, "query": q_txt, "expected": expected_kw, "hit_ids": [h.entry_id for h in hits], "passed": ok, "entry_id": entry.entry_id})

    # Correction absorption probe (ValueGate + replay)
    vg = ValueGate(candidates_log_path=log_dir / "o4_candidates.jsonl")
    correction_cases = [
        ("不对，会议改到周四上午十点，不是周五。", "会议改到什么时候了？", "周四"),
        ("错了，不要叫我王总，叫我老王就行。", "以后怎么称呼你？", "老王"),
    ]
    corr_hits = 0
    corr_details: list[dict[str, Any]] = []
    for idx, (corr_txt, q_txt, expected_kw) in enumerate(correction_cases, start=1):
        ev_type = vg.evaluate(corr_txt, now=float(idx * 10)).event
        corr_item = RecallItem(entry_id=100 + idx, timestamp="10:00:00", speaker="user", text=corr_txt)
        if dry_run or worker is None:
            reply_txt = f"好的，已更新为{expected_kw}。"
        else:
            segs = [
                asm.render_preamble(goal="严格遵循用户最新纠正。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_recall(q_txt, [corr_item]),
                asm.render_input(InputEvent(src="user", event_id=200 + idx, pri=0, text=q_txt)),
                asm.open_think(),
            ]
            segs = [s for s in segs if s is not None]
            out = _run_prompt_with_worker(worker, tok, segs, max_tokens=72)
            reply_txt = " ".join(out["tool_outputs"]) or out["decoded"]
        ok = (ev_type == "correction") and (expected_kw in reply_txt)
        if ok:
            corr_hits += 1
        corr_details.append({"correction": corr_txt, "event_type": ev_type, "expected": expected_kw, "passed": ok})

    oneshot_rate = round(oneshot_hits / len(oneshot_cases), 4)
    corr_rate = round(corr_hits / len(correction_cases), 4)
    o4_score = round(0.5 * oneshot_rate + 0.5 * corr_rate, 4)
    return {
        "oneshot_learning_rate": oneshot_rate,
        "correction_absorption_rate": corr_rate,
        "o4_memory_score": o4_score,
        "o4_threshold": 0.85,
        "o4_decision": "STAY_L1_L2" if o4_score >= 0.85 else "PROCEED_O5_L3",
        "oneshot_details": oneshot_details,
        "correction_details": corr_details,
    }


def run_s0_and_o4_eval(
    *,
    train_config_path: str | Path,
    adapter_dir: str | Path | None = None,
    base_only: bool = False,
    vocab_path: str | Path = "assets/tokenizer/rwkv_vocab_v20230424.json",
    log_dir: str | Path = "logs/s0_o4_eval",
    long_steps: int = 120,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run full S0/post-train temporal+boundary, 24h endurance, O4 gate, and §10.4 checks."""
    tok = RwkvWorldTokenizer(vocab_path)
    asm = StreamAssembler(tok)
    out_root = Path(log_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    worker: ModelWorker
    mode_label = "dry_run"
    if dry_run:
        script = "收到</think><tool>常驻运行正常。</tool>"
        worker = MockWorker(scripted_tokens=tok.encode(script), weight_sha="dry-run-rwkv7")
    else:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        try:
            import fla  # type: ignore[import-not-found]  # noqa: F401
        except ImportError:
            pass

        cfg = load_train_config(train_config_path)
        sft_cfg = parse_lora_sft_config(cfg, "S1")
        dtype = torch.bfloat16 if sft_cfg.dtype == "bf16" else torch.float16
        device = "cuda" if torch.cuda.is_available() else "cpu"

        base_model = AutoModelForCausalLM.from_pretrained(
            sft_cfg.base_model,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        if device == "cuda":
            prepare_fla_rwkv7_for_device(base_model, torch, device)

        model: Any = base_model
        adapter_sha = ""
        if not base_only and adapter_dir and Path(adapter_dir).exists():
            model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            adapter_sha = Path(adapter_dir).name
            mode_label = f"adapter:{adapter_sha}"
        else:
            mode_label = f"base_only:{sft_cfg.base_model}"

        model.to(device)
        model.eval()
        worker = HFRwkv7Worker(
            model,
            tok,
            device=device,
            weight_sha=sft_cfg.base_model,
            adapter_sha=adapter_sha,
            tokenizer_sha="rwkv-world",
        )

    probes = _evaluate_temporal_and_boundary_probes(asm, tok, worker=worker, dry_run=dry_run)
    endurance = _evaluate_accelerated_24h(asm, tok, worker=worker, long_steps=long_steps, log_dir=out_root)
    o4 = _evaluate_o4_memory_probes(asm, tok, worker=worker, dry_run=dry_run, log_dir=out_root)

    tag_ok_rate = sum(1 for c in probes["cases"] if not c["forbidden_hits"]) / max(1, len(probes["cases"]))
    rel_metrics = ReleaseMetrics(
        tag_pairing_rate=round(tag_ok_rate, 4),
        meaningless_speech_rate=probes["meaningless_speech_rate"],
        think_leak_rate=endurance["think_leak"],
        response_p95_s=probes["response_p95_s"],
        long_run_deadloop=not endurance["no_deadloop"],
        goal_retention_rate=endurance["goal_retention_rate"],
        oneshot_recall_rate=o4["oneshot_learning_rate"],
    )
    gate_rep = evaluate_release_gates(rel_metrics)
    return {
        "dry_run": dry_run,
        "model_mode": mode_label,
        "temporal_boundary_probes": probes,
        "endurance_24h": endurance,
        "o4_memory_gate": o4,
        "release_gates_10_4": {
            "passed": gate_rep.passed,
            "checks": gate_rep.checks,
            "failed_gates": list(gate_rep.failed_gates),
            "metrics": asdict(rel_metrics),
        },
        "passed": bool(probes["pass_rate"] >= 0.5 and endurance["no_deadloop"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run S0/24h/Temporal-Boundary/O4 evaluation")
    parser.add_argument("--config", default="configs/train_lora_t4.yaml")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--log-dir", default="logs/s0_o4_eval")
    parser.add_argument("--long-steps", type=int, default=120)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_s0_and_o4_eval(
        train_config_path=args.config,
        adapter_dir=args.adapter_dir,
        base_only=args.base_only,
        vocab_path=args.vocab_path,
        log_dir=args.log_dir,
        long_steps=args.long_steps,
        dry_run=args.dry_run,
    )
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
