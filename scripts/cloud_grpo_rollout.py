"""Cloud A100 S4 GRPO verifiable-reward rollout scorer (supports --dry-run)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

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
    parser = argparse.ArgumentParser(description="Score GRPO rollout batch with verifiable rewards")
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
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
