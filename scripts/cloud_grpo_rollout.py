"""Cloud A100 S4 GRPO + S5 RAFT rollout scorer and closed-loop runner."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from always_on.train.grpo_raft_engine import HFModelGRPORaftBackend, run_grpo_raft_loop
from always_on.train.rewards import RewardOutcome, compute_verifiable_reward


def run_reward_batch(outcomes: Sequence[RewardOutcome]) -> dict[str, object]:
    breakdowns = [compute_verifiable_reward(o) for o in outcomes]
    avg = sum(b.total for b in breakdowns) / len(breakdowns) if breakdowns else 0.0
    gated = sum(1 for b in breakdowns if b.hard_gated)
    return {
        "count": len(breakdowns),
        "mean_reward": round(avg, 4),
        "hard_gated_count": gated,
        "breakdowns": [asdict(b) for b in breakdowns],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score GRPO rollout batch and run S4/S5 RAFT loop")
    parser.add_argument("--config", default="configs/train_lora_a100.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--rollout-batch", type=int, default=None)
    parser.add_argument("--raft-top-fraction", type=float, default=0.5)
    parser.add_argument("--raft-min-reward", type=float, default=0.0)
    parser.add_argument("--live-model", action="store_true")
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--train-mode", choices=["lora", "state-gates", "full"], default="lora")
    parser.add_argument("--group-size", type=int, default=1)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--curriculum", choices=["default", "memory-rl", "v6-balanced"], default="default")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--rl-prompts-jsonl", default=None)
    parser.add_argument("--no-raft", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    sample_outcomes = [
        RewardOutcome(tags_valid=True, checklist_score=1.0, recall_used_correctly=True, rep4=0.05),
        RewardOutcome(tags_valid=True, checklist_score=0.5, think_leak_rate=0.2, rep4=0.10),
        RewardOutcome(tags_valid=False),
    ]
    summary = run_reward_batch(sample_outcomes)
    summary["dry_run"] = args.dry_run
    summary["live_model"] = args.live_model

    if args.output_dir is not None or not args.dry_run:
        out_dir = args.output_dir if args.output_dir is not None else "logs/cloud_grpo_raft"
        backend = None
        if args.live_model and not args.dry_run:
            backend = HFModelGRPORaftBackend(
                train_config_path=args.config,
                vocab_path=args.vocab_path,
                init_adapter_dir=args.init_adapter,
                output_dir=out_dir,
                lr=args.lr,
                max_new_tokens=args.max_new_tokens,
                train_mode=args.train_mode,
                group_size=args.group_size,
                kl_coef=args.kl_coef,
                curriculum=args.curriculum,
                rl_prompts_jsonl=args.rl_prompts_jsonl,
            )
        summary["grpo_raft"] = run_grpo_raft_loop(
            train_config_path=args.config,
            output_dir=out_dir,
            rounds=args.rounds,
            rollout_batch_override=args.rollout_batch,
            raft_top_fraction=args.raft_top_fraction,
            raft_min_reward=args.raft_min_reward,
            dry_run=args.dry_run,
            apply_raft=not args.no_raft,
            backend=backend,
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
