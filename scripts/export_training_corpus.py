"""Export validated T1-T5 training corpus with BFD packing and token/loss-mask statistics."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler, Tokenizer, Utf8ByteTokenizer
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.train.dataset import (
    TrainingSample,
    build_training_sample,
    export_samples_jsonl,
    pack_bfd,
)
from always_on.train.synth import TaskType, synthesize_trajectory, validate_trajectory

DEFAULT_VOCAB = Path(__file__).resolve().parents[1] / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def export_corpus(
    *,
    output_dir: str | Path,
    samples_per_task: int = 10,
    max_length: int = 4096,
    tokenizer_kind: str = "rwkv",
    vocab_path: str | Path = DEFAULT_VOCAB,
) -> dict[str, Any]:
    """Synthesize, validate, pack, and export T1-T5 samples with summary statistics."""
    tok: Tokenizer
    if tokenizer_kind == "rwkv":
        tok = RwkvWorldTokenizer(vocab_path)
    elif tokenizer_kind == "utf8":
        tok = Utf8ByteTokenizer()
    else:
        raise ValueError(f"Unsupported tokenizer_kind: {tokenizer_kind!r}")

    asm = StreamAssembler(tokenizer=tok)
    tasks: tuple[TaskType, ...] = ("T1", "T2", "T3", "T4", "T5")
    samples: list[TrainingSample] = []

    for task in tasks:
        for seed in range(samples_per_task):
            segs = synthesize_trajectory(task, asm, seed=seed)
            violations = validate_trajectory(segs)
            if violations:
                raise ValueError(f"Validation failed for {task} seed={seed}: {violations}")
            samples.append(build_training_sample(f"{task}_{seed}", task, segs))

    packed = pack_bfd(samples, max_length=max_length)
    total_tokens = sum(len(s.input_ids) for s in samples)
    loss_tokens = sum(sum(1 for m in s.loss_mask if m) for s in samples)
    packing_capacity = len(packed) * max_length

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    corpus_path = out_root / "corpus_t1_t5.jsonl"
    packed_path = out_root / "packed_bfd.jsonl"
    stats_path = out_root / "stats.json"

    export_samples_jsonl(samples, corpus_path)
    with packed_path.open("w", encoding="utf-8") as f:
        for p in packed:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")

    stats = {
        "tokenizer": tokenizer_kind,
        "sample_count": len(samples),
        "packed_count": len(packed),
        "max_length": max_length,
        "total_tokens": total_tokens,
        "loss_tokens": loss_tokens,
        "loss_token_ratio": round(loss_tokens / total_tokens, 4) if total_tokens else 0.0,
        "packing_efficiency": round(total_tokens / packing_capacity, 4) if packing_capacity else 0.0,
        "corpus_path": str(corpus_path),
        "packed_path": str(packed_path),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export T1-T5 training corpus with BFD packing")
    parser.add_argument("--output-dir", default="logs/corpus")
    parser.add_argument("--samples-per-task", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--tokenizer", choices=["rwkv", "utf8"], default="rwkv")
    args = parser.parse_args(list(argv) if argv is not None else None)

    stats = export_corpus(
        output_dir=args.output_dir,
        samples_per_task=args.samples_per_task,
        max_length=args.max_length,
        tokenizer_kind=args.tokenizer,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
