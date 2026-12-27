"""Cloud A100 S1-S3 LoRA SFT launcher with local --dry-run dataset validation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from always_on.train.cloud_runner import prepare_cloud_bundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch or dry-run Cloud A100 LoRA SFT")
    parser.add_argument("--config", default="configs/train_lora_a100.yaml")
    parser.add_argument("--stage", choices=["S1", "S2", "S3"], default="S1")
    parser.add_argument("--output-dir", default="logs/cloud_sft")
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = prepare_cloud_bundle(
        train_config_path=args.config,
        stage=args.stage,
        output_dir=args.output_dir,
        samples_per_task=args.samples_per_task,
    )
    print(json.dumps(asdict(manifest), ensure_ascii=False, indent=2))

    if args.dry_run:
        return 0

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
        import trl  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"Missing cloud GPU training dependency ({exc}). Use --dry-run locally or install `.[cloud-gpu]`."
        ) from exc

    # Cloud GPU entrypoint placeholder once torch/peft/trl are installed on A100
    out_marker = Path(args.output_dir) / f"{args.stage.lower()}_ready.flag"
    out_marker.write_text("ready", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
