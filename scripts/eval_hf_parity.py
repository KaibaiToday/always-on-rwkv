"""Verify chunk-parallel prefill vs step-by-step eager parity on HFRwkv7Worker (§2.3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.cuda_env import prepare_fla_rwkv7_for_device
from always_on.runtime.hf_worker import check_prefill_eager_parity
from always_on.train.cloud_runner import load_train_config
from always_on.train.lora_sft import parse_lora_sft_config


def run_hf_parity_check(
    *,
    train_config_path: str | Path,
    vocab_path: str | Path,
    text: str = "<|system|>你是常驻智能体。</|system|>\n<think>先观察环境</think><tool>你好！</tool>",
    tol: float = 1e-1,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compare chunk prefill logits against step-by-step eager forward logits."""
    tok = RwkvWorldTokenizer(vocab_path)
    token_ids = tok.encode(text)

    if dry_run:
        rng = np.random.default_rng(42)
        vocab_w = max(token_ids) + 1 if token_ids else 64
        chunk_logits = rng.standard_normal((len(token_ids), vocab_w)).astype(np.float32)
        eager_logits = chunk_logits + rng.normal(0.0, 1e-4, size=chunk_logits.shape).astype(np.float32)
        rep = check_prefill_eager_parity(chunk_logits, eager_logits, token_ids, tol=tol)
        return {
            "dry_run": True,
            "base_model": "dry-run",
            "token_count": rep.token_count,
            "max_logits_diff": round(rep.max_logits_diff, 6),
            "max_nll_diff": round(rep.max_nll_diff, 6),
            "tol": tol,
            "passed": rep.passed,
        }

    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise SystemExit(
            f"Missing cloud GPU dependency ({exc}). Use --dry-run locally or install `.[cloud-gpu]`."
        ) from exc

    try:
        import fla  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        pass

    cfg = load_train_config(train_config_path)
    sft_cfg = parse_lora_sft_config(cfg, "S1")
    dtype = torch.bfloat16 if sft_cfg.dtype == "bf16" else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        sft_cfg.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if device == "cuda":
        prepare_fla_rwkv7_for_device(model, torch, device)
    model.to(device)
    model.eval()

    ids_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        chunk_out = model(input_ids=ids_tensor, use_cache=False)
        chunk_logits = chunk_out.logits[0].detach().to(torch.float32).cpu().numpy()

        eager_rows: list[np.ndarray] = []
        past: Any = None
        for tid in token_ids:
            step_in = torch.tensor([[tid]], dtype=torch.long, device=device)
            step_out = model(input_ids=step_in, past_key_values=past, use_cache=True)
            past = step_out.past_key_values
            eager_rows.append(step_out.logits[0, -1].detach().to(torch.float32).cpu().numpy())
        eager_logits = np.stack(eager_rows, axis=0)

    rep = check_prefill_eager_parity(chunk_logits, eager_logits, token_ids, tol=tol)
    return {
        "dry_run": False,
        "base_model": sft_cfg.base_model,
        "device": device,
        "dtype": sft_cfg.dtype,
        "token_count": rep.token_count,
        "max_logits_diff": round(rep.max_logits_diff, 6),
        "max_nll_diff": round(rep.max_nll_diff, 6),
        "tol": tol,
        "passed": rep.passed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify RWKV-7 prefill vs eager step parity")
    parser.add_argument("--config", default="configs/train_lora_l4.yaml")
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--tol", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_hf_parity_check(
        train_config_path=args.config,
        vocab_path=args.vocab_path,
        tol=args.tol,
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
