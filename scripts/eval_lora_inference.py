"""One-click LoRA inference & Always-On protocol verification script (§3.2 & §10.4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler, Tokenizer
from always_on.core.protocol import FORBIDDEN_PHRASES, EnvEvent, InputEvent
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.parser import StreamParser
from always_on.train.cloud_runner import load_train_config
from always_on.train.lora_sft import (
    install_t4_rwkv7_fallback,
    parse_lora_sft_config,
    should_use_fused_recurrent,
)


def evaluate_generated_tokens(token_ids: Sequence[int], tokenizer: Tokenizer) -> dict[str, Any]:
    """Parse model-generated tokens and verify I1/I3 protocol compliance."""
    decoded = tokenizer.decode(list(token_ids))
    forbidden_hits = [s for s in FORBIDDEN_PHRASES if s in decoded]

    parser = StreamParser(tokenizer)
    parser.on_orchestrator_open_think()
    for tid in token_ids:
        parser.push(tid)
    events = parser.take_tool_events()
    tool_outputs = [ev.text for ev in events if ev.status == "ok"]

    protocol_valid = len(forbidden_hits) == 0 and (len(tool_outputs) > 0 or len(decoded.strip()) > 0)
    return {
        "generated_tokens": len(token_ids),
        "decoded_text": decoded,
        "tool_outputs": tool_outputs,
        "forbidden_hits": forbidden_hits,
        "protocol_valid": protocol_valid,
    }


def build_eval_prompt_ids(
    tokenizer: Tokenizer,
    *,
    goal: str,
    user_prompt: str,
) -> list[int]:
    """Assemble canonical Always-On RWKV prompt ending with open `<think>`."""
    asm = StreamAssembler(tokenizer)
    segs = [
        asm.render_preamble(goal=goal),
        asm.render_env(EnvEvent(t="2026-12-27T20:00:00", idle=0.0, since_memo=0)),
        asm.render_input(InputEvent(src="user", event_id=1, pri=1, text=user_prompt, final=True)),
        asm.open_think(),
    ]
    ids: list[int] = []
    for seg in segs:
        ids.extend(seg.token_ids)
    return ids


def run_lora_inference_eval(
    *,
    train_config_path: str | Path,
    adapter_dir: str | Path | None,
    vocab_path: str | Path,
    goal: str = "自然对话与及时提醒",
    user_prompt: str = "今天下午三点提醒我开会",
    max_new_tokens: int = 96,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one-click inference on trained LoRA adapter (or deterministic dry-run)."""
    tok = RwkvWorldTokenizer(vocab_path)
    prompt_ids = build_eval_prompt_ids(tok, goal=goal, user_prompt=user_prompt)

    if dry_run:
        scripted = "先记下三点开会</think><tool>好的，我会在今天下午三点提醒你开会。</tool>"
        gen_ids = tok.encode(scripted)
        eval_res = evaluate_generated_tokens(gen_ids, tok)
        return {
            "dry_run": True,
            "base_model": "dry-run",
            "adapter_dir": str(adapter_dir) if adapter_dir else None,
            "prompt_tokens": len(prompt_ids),
            **eval_res,
        }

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
    used_adapter: str | None = None
    if adapter_dir and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        used_adapter = str(adapter_dir)

    model.to(device)
    model.eval()

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        out_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            use_cache=True,
        )
    gen_ids = out_ids[0, len(prompt_ids) :].tolist()
    eval_res = evaluate_generated_tokens(gen_ids, tok)
    return {
        "dry_run": False,
        "base_model": sft_cfg.base_model,
        "adapter_dir": used_adapter,
        "prompt_tokens": len(prompt_ids),
        **eval_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained Always-On RWKV LoRA adapter")
    parser.add_argument("--config", default="configs/train_lora_t4.yaml")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--goal", default="自然对话与及时提醒")
    parser.add_argument("--prompt", default="今天下午三点提醒我开会")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_lora_inference_eval(
        train_config_path=args.config,
        adapter_dir=args.adapter_dir,
        vocab_path=args.vocab_path,
        goal=args.goal,
        user_prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if summary["protocol_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
