"""End-to-end Executive + HFRwkv7Worker (or MockWorker --dry-run) live closed-loop verifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.memory import Consolidator, EpisodicLog, MemoStore, RecallEngine, ValueGate
from always_on.perception.adapters import EnvAggregator, TextAdapter
from always_on.runtime.budget import BudgetController
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.hf_worker import HFRwkv7Worker
from always_on.runtime.parser import StreamParser
from always_on.runtime.surprise import SurpriseGate
from always_on.runtime.worker import MockWorker, ModelWorker, SamplingConfig
from always_on.train.cloud_runner import load_train_config
from always_on.train.lora_sft import (
    install_t4_rwkv7_fallback,
    parse_lora_sft_config,
    should_use_fused_recurrent,
)


def run_live_executive_eval(
    *,
    train_config_path: str | Path,
    adapter_dir: str | Path | None,
    vocab_path: str | Path,
    log_dir: str | Path,
    steps_per_turn: int = 140,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run a 2-turn Always-On Executive closed loop with HFRwkv7Worker (or MockWorker --dry-run)."""
    tok = RwkvWorldTokenizer(vocab_path)
    asm = StreamAssembler(tok)
    out_root = Path(log_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    worker: ModelWorker
    if dry_run:
        script = (
            "记下三点开会</think><tool>好的，今天下午三点提醒你开会。</tool>"
            "已回忆安排</think><tool>你今天下午三点有个会议。</tool>"
        )
        worker = MockWorker(scripted_tokens=tok.encode(script), weight_sha="dry-run-rwkv7")
        version = StateVersion(weight_sha="dry-run-rwkv7", adapter_sha="", tokenizer_sha="mock-tok")
    else:
        try:
            import torch
            from transformers import AutoModelForCausalLM
            from peft import PeftModel
        except ImportError as exc:
            raise SystemExit(
                f"Missing cloud GPU inference dependency ({exc}). Use --dry-run locally or install `.[cloud-gpu]`."
            ) from exc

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
            props = torch.cuda.get_device_properties(0)
            major = getattr(props, "major", None)
            smem = getattr(props, "shared_memory_per_block_optin", None) or getattr(
                props, "shared_memory_per_block", None
            )
            if should_use_fused_recurrent(compute_capability_major=major, shared_mem_bytes=smem):
                install_t4_rwkv7_fallback(torch)

        model: Any = base_model
        adapter_sha = ""
        if adapter_dir and Path(adapter_dir).exists():
            model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            adapter_sha = Path(adapter_dir).name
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
        version = StateVersion(
            weight_sha=sft_cfg.base_model,
            adapter_sha=adapter_sha,
            tokenizer_sha="rwkv-world",
        )

    delivered: list[str] = []
    bus = InputBus(min_source_interval_ms=0, max_interrupts_per_200ms=10)
    ep_log = EpisodicLog(out_root / "episodes.jsonl")
    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=StateManager(version=version, ring_size=8),
        parser=StreamParser(tok),
        bus=bus,
        env_agg=EnvAggregator(start_time=0.0),
        outbox=Outbox(min_interval_s=0.0, sink=delivered.append),
        monitor=ImmunityMonitor(rep4_warn=0.5, rep4_danger=0.8),
        ladder=ImmunityLadder(),
        sampling=SamplingConfig(temperature=0.7, top_p=0.8, repetition_penalty=1.08),
        env_period_s=10.0,
        snapshot_period_s=5.0,
        surprise_gate=SurpriseGate(baseline_window=32),
        memory_log=ep_log,
        recall_engine=RecallEngine(ep_log, k=2),
        value_gate=ValueGate(candidates_log_path=out_root / "candidates.jsonl"),
        memo_store=MemoStore(),
        consolidator=Consolidator(consolidate_tokens=16000, consolidate_minutes=15.0),
        budget_controller=BudgetController(),
    )

    ex.boot("记住用户日程并简洁回应", now=0.0)
    adapter = TextAdapter(bus)

    adapter.push_text("今天下午三点提醒我开会", now=0.1)
    for i in range(1, steps_per_turn + 1):
        ex.tick_once(now=0.1 + i * 0.1)

    t2_start = 0.1 + (steps_per_turn + 1) * 0.1
    adapter.push_text("我今天下午有什么安排？", now=t2_start)
    for i in range(1, steps_per_turn + 1):
        ex.tick_once(now=t2_start + i * 0.1)

    return {
        "dry_run": dry_run,
        "steps_executed": steps_per_turn * 2,
        "delivered": delivered,
        "delivered_count": len(delivered),
        "episodes_logged": len(ep_log.all_entries()),
        "recall_queries": ex.recall_queries,
        "passed": len(delivered) >= 1,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 5-layer Executive + HFRwkv7Worker live eval")
    parser.add_argument("--config", default="configs/train_lora_l4.yaml")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--log-dir", default="logs/live_exec_eval")
    parser.add_argument("--steps-per-turn", type=int, default=140)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_live_executive_eval(
        train_config_path=args.config,
        adapter_dir=args.adapter_dir,
        vocab_path=args.vocab_path,
        log_dir=args.log_dir,
        steps_per_turn=args.steps_per_turn,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
