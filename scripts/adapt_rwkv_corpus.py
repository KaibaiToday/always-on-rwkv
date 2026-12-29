"""CLI to adapt official RWKV / HuggingFace chat corpora into Always-On SFT & RL datasets."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.train.dataset import build_training_sample
from always_on.train.rwkv_corpus_adapter import (
    adapt_dialogue_to_always_on_segments,
    adapt_dialogue_to_post_reply_silent_rl_record,
    adapt_dialogue_to_rl_prompt_record,
    generate_state_memory_and_time_trajectories,
    parse_dialogue_record,
    stitch_single_turn_dialogues,
)
from scripts.repair_silence_masks import count_unmasked_silent_think_close


def _iter_records_from_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj


def _iter_records_from_hf(repo_id: str, split: str, config: str | None) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            f"The `datasets` package is required for --hf-dataset ({exc})."
        ) from exc

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if config:
        ds = load_dataset(repo_id, config, **kwargs)
    else:
        ds = load_dataset(repo_id, **kwargs)
    for row in ds:
        if isinstance(row, dict):
            yield row


def adapt_corpus_records(
    records: Iterable[dict[str, Any]],
    *,
    output_dir: str | Path,
    vocab_path: str | Path,
    max_samples: int = 500,
    include_silent_ticks: bool = True,
    max_turns: int = 6,
    stitch_single_turns: int = 1,
    add_memory_time_samples: int = 0,
    include_silent_rl: bool = False,
) -> dict[str, Any]:
    """Adapt up to `max_samples` dialogue records into SFT JSONL, RL prompts, and manifest."""
    tok = RwkvWorldTokenizer(vocab_path)
    asm = StreamAssembler(tok)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    sft_lines: list[str] = []
    rl_lines: list[str] = []
    rejected = 0
    total_tokens = 0
    active_tokens = 0
    leaks = 0

    parsed_turns: list[list[Any]] = []
    target_raw = max_samples * stitch_single_turns if stitch_single_turns > 1 else max_samples
    for rec in records:
        if len(parsed_turns) >= target_raw * 2:
            break
        turns = parse_dialogue_record(rec)
        if not turns:
            rejected += 1
            continue
        parsed_turns.append(turns)
        if stitch_single_turns <= 1 and len(parsed_turns) >= max_samples:
            break

    if stitch_single_turns > 1:
        parsed_turns = stitch_single_turn_dialogues(parsed_turns, group_size=stitch_single_turns)

    for idx, turns in enumerate(parsed_turns):
        if len(sft_lines) >= max_samples:
            break
        try:
            segs = adapt_dialogue_to_always_on_segments(
                turns,
                asm,
                seed=idx,
                include_silent_ticks=include_silent_ticks,
                max_turns=max_turns,
            )
            sample = build_training_sample(f"rwkv_adapt_{len(sft_lines)}", "T1", segs)
            leaks += count_unmasked_silent_think_close(sample.input_ids, sample.loss_mask, tok)
            total_tokens += len(sample.input_ids)
            active_tokens += sum(1 for m in sample.loss_mask if m)
            sft_lines.append(json.dumps(asdict(sample), ensure_ascii=False))

            rl_rec = adapt_dialogue_to_rl_prompt_record(turns, seed=idx)
            if rl_rec is not None:
                rl_lines.append(json.dumps(rl_rec, ensure_ascii=False))
            if include_silent_rl and idx % 2 == 0:
                sil_rec = adapt_dialogue_to_post_reply_silent_rl_record(turns, seed=idx)
                if sil_rec is not None:
                    rl_lines.append(json.dumps(sil_rec, ensure_ascii=False))
        except Exception:
            rejected += 1

    if add_memory_time_samples > 0:
        gen_sft, gen_rl = generate_state_memory_and_time_trajectories(
            asm,
            count=add_memory_time_samples,
        )
        for sid, ttype, segs in gen_sft:
            sample = build_training_sample(sid, ttype, segs)
            leaks += count_unmasked_silent_think_close(sample.input_ids, sample.loss_mask, tok)
            total_tokens += len(sample.input_ids)
            active_tokens += sum(1 for m in sample.loss_mask if m)
            sft_lines.append(json.dumps(asdict(sample), ensure_ascii=False))
        for rl_rec in gen_rl:
            rl_lines.append(json.dumps(rl_rec, ensure_ascii=False))

    sft_path = out_root / "adapted_always_on_train.jsonl"
    rl_path = out_root / "adapted_rl_prompts.jsonl"
    sft_path.write_text(("\n".join(sft_lines) + "\n") if sft_lines else "", encoding="utf-8")
    rl_path.write_text(("\n".join(rl_lines) + "\n") if rl_lines else "", encoding="utf-8")

    manifest = {
        "adapted_count": len(sft_lines),
        "rl_prompt_count": len(rl_lines),
        "rejected_count": rejected,
        "total_tokens": total_tokens,
        "active_loss_tokens": active_tokens,
        "silent_think_mask_leaks": leaks,
        "sft_path": str(sft_path),
        "rl_path": str(rl_path),
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Adapt official RWKV / HF chat datasets to Always-On format")
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--hf-dataset", default=None)
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-config", default=None)
    parser.add_argument("--output-dir", default="datasets/rwkv_adapted")
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--stitch-single-turns", type=int, default=1)
    parser.add_argument("--add-memory-time-samples", type=int, default=0)
    parser.add_argument("--include-silent-rl", action="store_true")
    parser.add_argument("--no-silent-ticks", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.dry_run:
        demo_rows = [
            {"text": "User: 最近想系统学一下线性注意力。\n\nAssistant: <think>用户对线性注意力感兴趣，简明切入即可。</think>可以从 RWKV-7 的状态更新公式开始看起。"},
            {"messages": [{"role": "user", "content": "周末适合去哪里散步？"}, {"role": "assistant", "content": "如果天气不错，附近的公园或河边步道都很合适。"}]},
        ]
        summary = adapt_corpus_records(
            demo_rows,
            output_dir=args.output_dir,
            vocab_path=args.vocab_path,
            max_samples=args.max_samples,
            include_silent_ticks=not args.no_silent_ticks,
            max_turns=args.max_turns,
            stitch_single_turns=args.stitch_single_turns,
            add_memory_time_samples=args.add_memory_time_samples,
            include_silent_rl=args.include_silent_rl,
        )
        print(json.dumps({"dry_run": True, **summary}, ensure_ascii=False, indent=2))
        return 0

    if not args.input_jsonl and not args.hf_dataset:
        raise SystemExit("Provide either --input-jsonl or --hf-dataset (or pass --dry-run).")

    if args.input_jsonl:
        records = _iter_records_from_jsonl(Path(args.input_jsonl))
    else:
        records = _iter_records_from_hf(args.hf_dataset, args.hf_split, args.hf_config)

    summary = adapt_corpus_records(
        records,
        output_dir=args.output_dir,
        vocab_path=args.vocab_path,
        max_samples=args.max_samples,
        include_silent_ticks=not args.no_silent_ticks,
        max_turns=args.max_turns,
        stitch_single_turns=args.stitch_single_turns,
        add_memory_time_samples=args.add_memory_time_samples,
        include_silent_rl=args.include_silent_rl,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
