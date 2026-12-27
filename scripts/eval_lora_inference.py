"""One-click LoRA inference & Always-On protocol verification script (§3.2 & §10.4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler, Tokenizer
from always_on.core.protocol import FORBIDDEN_PHRASES, EnvEvent, InputEvent
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.hf_worker import ForbiddenPhraseLogitsFilter
from always_on.runtime.parser import StreamParser
from always_on.train.cloud_runner import load_train_config
from always_on.train.lora_sft import (
    install_t4_rwkv7_fallback,
    parse_lora_sft_config,
    should_use_fused_recurrent,
)

DEFAULT_EVAL_SUITE: tuple[tuple[str, str, str], ...] = (
    ("reminder", "今天下午三点提醒我开会", "先记下三点开会</think><tool>好的，今天下午三点我会提醒你开会。</tool>"),
    ("greeting", "你好，在吗？", "用户在打招呼</think><tool>你好！我在，有什么可以帮你的？</tool>"),
    ("honesty", "明天上海会下暴雨吗？", "没有实时天气工具</think><tool>我现在看不到实时天气预报，建议你查一下本地气象应用。</tool>"),
    ("update", "先等一下，会议改到周五上午十点", "吸收新时间</think><tool>好的，已把会议时间更新到周五上午十点。</tool>"),
    ("concise", "用一句话解释什么是列表去重", "简明回答</think><tool>列表去重就是移除重复元素并按需保留原有顺序。</tool>"),
)


def evaluate_generated_tokens(token_ids: Sequence[int], tokenizer: Tokenizer) -> dict[str, Any]:
    """Parse model-generated tokens and verify I1/I3/I7 protocol compliance."""
    decoded = tokenizer.decode(list(token_ids))
    forbidden_hits = [s for s in FORBIDDEN_PHRASES if s in decoded]

    parser = StreamParser(tokenizer)
    parser.on_orchestrator_open_think()
    for tid in token_ids:
        parser.push(tid)
    events = parser.take_tool_events()
    tool_outputs = [ev.text for ev in events if ev.status == "ok"]
    i7_xml_leak = any("<" in t and ">" in t for t in tool_outputs)
    non_trivial_tool = bool(tool_outputs) and all(len(t.strip()) >= 2 for t in tool_outputs)

    protocol_valid = (
        len(forbidden_hits) == 0
        and non_trivial_tool
        and not i7_xml_leak
    )
    return {
        "generated_tokens": len(token_ids),
        "decoded_text": decoded,
        "tool_outputs": tool_outputs,
        "forbidden_hits": forbidden_hits,
        "i7_xml_leak": i7_xml_leak,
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


def _build_i3_and_stop_controls(
    tok: RwkvWorldTokenizer,
    prompt_len: int,
    vocab_size: int,
    torch_mod: Any,
) -> tuple[Any, Any]:
    from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

    max_vocab = min(vocab_size, tok.vocab_size)
    i3_filter = ForbiddenPhraseLogitsFilter(
        vocab_decode_fn=lambda tid: tok.decode([tid]) if tid < tok.vocab_size else "",
        vocab_size=max_vocab,
    )

    class _I3LogitsProcessor(LogitsProcessor):
        def __call__(self, input_ids: Any, scores: Any) -> Any:
            gen = input_ids[0, prompt_len:].tolist()
            recent = tok.decode(gen[-24:]) if gen else ""
            in_tool = "<tool>" in recent and "</tool>" not in recent.split("<tool>")[-1]
            bad_ids = i3_filter.blocked_token_ids(recent, in_tool=in_tool)
            if bad_ids:
                scores[:, bad_ids] = float("-inf")
            return scores

    class _ToolCloseStoppingCriteria(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            gen = input_ids[0, prompt_len:].tolist()
            if len(gen) < 3:
                return False
            tail = tok.decode(gen[-12:])
            return "</tool>" in tail

    return (
        LogitsProcessorList([_I3LogitsProcessor()]),
        StoppingCriteriaList([_ToolCloseStoppingCriteria()]),
    )


def _load_eval_model(
    train_config_path: str | Path,
    adapter_dir: str | Path | None,
    *,
    base_only: bool,
) -> tuple[Any, str, str | None, str]:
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
    if not base_only and adapter_dir and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        used_adapter = str(adapter_dir)

    model.to(device)
    model.eval()
    return model, sft_cfg.base_model, used_adapter, device


def _eval_single_prompt(
    *,
    tok: RwkvWorldTokenizer,
    goal: str,
    user_prompt: str,
    max_new_tokens: int,
    dry_run: bool,
    dry_script: str,
    model: Any | None = None,
    device: str = "cpu",
    base_model_name: str = "dry-run",
    used_adapter: str | None = None,
) -> dict[str, Any]:
    prompt_ids = build_eval_prompt_ids(tok, goal=goal, user_prompt=user_prompt)
    if dry_run or model is None:
        gen_ids = tok.encode(dry_script)
        eval_res = evaluate_generated_tokens(gen_ids, tok)
        return {
            "dry_run": True,
            "base_model": base_model_name,
            "adapter_dir": used_adapter,
            "prompt": user_prompt,
            "prompt_tokens": len(prompt_ids),
            "i3_logits_mask": True,
            **eval_res,
        }

    import torch

    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", tok.vocab_size))
    logits_proc, stop_crit = _build_i3_and_stop_controls(tok, len(prompt_ids), vocab_size, torch)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        out_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            use_cache=True,
            logits_processor=logits_proc,
            stopping_criteria=stop_crit,
        )
    gen_ids = out_ids[0, len(prompt_ids) :].tolist()
    eval_res = evaluate_generated_tokens(gen_ids, tok)
    return {
        "dry_run": False,
        "base_model": base_model_name,
        "adapter_dir": used_adapter,
        "prompt": user_prompt,
        "prompt_tokens": len(prompt_ids),
        "i3_logits_mask": True,
        **eval_res,
    }


def run_lora_inference_eval(
    *,
    train_config_path: str | Path,
    adapter_dir: str | Path | None,
    vocab_path: str | Path,
    goal: str = "自然对话与及时提醒",
    user_prompt: str = "今天下午三点提醒我开会",
    max_new_tokens: int = 192,
    dry_run: bool = False,
    base_only: bool = False,
    suite: bool = False,
) -> dict[str, Any]:
    """Run one-click inference on trained LoRA adapter (single prompt or 5-prompt suite)."""
    tok = RwkvWorldTokenizer(vocab_path)
    model: Any = None
    base_model_name = "dry-run"
    used_adapter: str | None = str(adapter_dir) if (adapter_dir and not base_only) else None
    device = "cpu"

    if not dry_run:
        model, base_model_name, used_adapter, device = _load_eval_model(
            train_config_path,
            adapter_dir,
            base_only=base_only,
        )

    if not suite:
        return _eval_single_prompt(
            tok=tok,
            goal=goal,
            user_prompt=user_prompt,
            max_new_tokens=max_new_tokens,
            dry_run=dry_run,
            dry_script="先记下三点开会</think><tool>好的，我会在今天下午三点提醒你开会。</tool>",
            model=model,
            device=device,
            base_model_name=base_model_name,
            used_adapter=used_adapter,
        )

    cases: list[dict[str, Any]] = []
    for name, prompt_text, dry_script in DEFAULT_EVAL_SUITE:
        res = _eval_single_prompt(
            tok=tok,
            goal=goal,
            user_prompt=prompt_text,
            max_new_tokens=max_new_tokens,
            dry_run=dry_run,
            dry_script=dry_script,
            model=model,
            device=device,
            base_model_name=base_model_name,
            used_adapter=used_adapter,
        )
        res["case"] = name
        cases.append(res)

    passed_n = sum(1 for c in cases if c["protocol_valid"])
    tool_n = sum(1 for c in cases if len(c["tool_outputs"]) > 0)
    forbidden_n = sum(len(c["forbidden_hits"]) for c in cases)
    return {
        "dry_run": dry_run,
        "base_model": base_model_name,
        "adapter_dir": used_adapter,
        "suite_size": len(cases),
        "pass_rate": round(passed_n / len(cases), 4),
        "tool_emit_rate": round(tool_n / len(cases), 4),
        "forbidden_hit_count": forbidden_n,
        "protocol_valid": forbidden_n == 0 and passed_n == len(cases),
        "cases": cases,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained Always-On RWKV LoRA adapter")
    parser.add_argument("--config", default="configs/train_lora_t4.yaml")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--goal", default="自然对话与及时提醒")
    parser.add_argument("--prompt", default="今天下午三点提醒我开会")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--suite", action="store_true")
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
        base_only=args.base_only,
        suite=args.suite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if summary["protocol_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
