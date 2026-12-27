"""Cloud A100/L4/T4/G4 LoRA SFT launcher with 65k RWKV World tokenizer & --dry-run."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from always_on.train.lora_sft import run_lora_sft_training


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch or dry-run Cloud LoRA SFT")
    parser.add_argument("--config", default="configs/train_lora_a100.yaml")
    parser.add_argument("--stage", choices=["S1", "S2", "S3"], default="S1")
    parser.add_argument("--output-dir", default="logs/cloud_sft")
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--tokenizer", choices=["rwkv", "utf8"], default="rwkv")
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--pack-max-length", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_lora_sft_training(
        train_config_path=args.config,
        stage=args.stage,
        output_dir=args.output_dir,
        samples_per_task=args.samples_per_task,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        tokenizer_kind=args.tokenizer,
        vocab_path=args.vocab_path,
        init_adapter_dir=args.init_adapter,
        epochs_override=args.epochs,
        pack_max_length_override=args.pack_max_length,
        lr_override=args.lr,
        dataset_path=args.dataset_path,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
