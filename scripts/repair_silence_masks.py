"""Repair silent </think> loss masks in JSONL corpora and export balanced temporal_v3."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.train.dataset import build_training_sample
from always_on.train.synth import audit_silent_think_masks
from always_on.train.temporal_synth import (
    CATEGORY_TO_TASK,
    generate_fallback_temporal_specs,
    temporal_spec_to_segments,
)


def count_unmasked_silent_think_close(input_ids: Sequence[int], loss_mask: Sequence[bool], tok: RwkvWorldTokenizer) -> int:
    """Count `</think>` spans in `input_ids` not followed by `<tool>`/`<memo>` that still have active loss."""
    close_think = tok.encode("</think>")
    open_tool = tok.encode("<tool>")
    open_memo = tok.encode("<memo>")
    n = len(input_ids)
    c_len = len(close_think)
    leaks = 0
    for i in range(n - c_len + 1):
        if list(input_ids[i : i + c_len]) == close_think:
            after = list(input_ids[i + c_len :])
            if after[: len(open_tool)] == open_tool or after[: len(open_memo)] == open_memo:
                continue
            if any(loss_mask[i : i + c_len]):
                leaks += 1
    return leaks


def repair_sample_record(record: dict, tok: RwkvWorldTokenizer) -> tuple[dict, int]:
    """Mask `</think>` tokens in a JSONL sample dict whenever not followed by `<tool>` or `<memo>`."""
    input_ids = list(record["input_ids"])
    loss_mask = list(record["loss_mask"])
    labels = list(record["labels"])

    close_think = tok.encode("</think>")
    open_tool = tok.encode("<tool>")
    open_memo = tok.encode("<memo>")
    c_len = len(close_think)
    repaired_spans = 0

    for i in range(len(input_ids) - c_len + 1):
        if input_ids[i : i + c_len] == close_think:
            after = input_ids[i + c_len :]
            if after[: len(open_tool)] == open_tool or after[: len(open_memo)] == open_memo:
                continue
            changed = False
            for j in range(i, i + c_len):
                if loss_mask[j] or labels[j] != -100:
                    loss_mask[j] = False
                    labels[j] = -100
                    changed = True
            if changed:
                repaired_spans += 1

    updated = dict(record)
    updated["loss_mask"] = loss_mask
    updated["labels"] = labels
    return updated, repaired_spans


def repair_jsonl_silent_think_masks(
    in_path: str | Path,
    out_path: str | Path,
    tok: RwkvWorldTokenizer,
) -> dict[str, int]:
    """Repair all samples in `in_path` and write to `out_path`."""
    src = Path(in_path)
    dst = Path(out_path)
    lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_lines: list[str] = []
    samples_modified = 0
    spans_repaired = 0

    for ln in lines:
        rec = json.loads(ln)
        fixed, n_spans = repair_sample_record(rec, tok)
        if n_spans > 0:
            samples_modified += 1
            spans_repaired += n_spans
        out_lines.append(json.dumps(fixed, ensure_ascii=False))

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {
        "total_samples": len(lines),
        "samples_modified": samples_modified,
        "spans_repaired": spans_repaired,
    }


def export_temporal_v3(
    *,
    repaired_v2_mixed: str | Path,
    out_dir: str | Path,
    vocab_path: str | Path,
) -> dict[str, object]:
    """Combine repaired temporal_v2 mixed corpus with deterministic honesty & boundary trajectories."""
    tok = RwkvWorldTokenizer(vocab_path)
    asm = StreamAssembler(tok)
    base_lines = [ln for ln in Path(repaired_v2_mixed).read_text(encoding="utf-8").splitlines() if ln.strip()]

    extra_records: list[str] = []
    for cat, count in (("no_recall_honesty", 18), ("env_input_boundary", 18)):
        specs = generate_fallback_temporal_specs(cat, count, seed=500)
        task_type = CATEGORY_TO_TASK[cat]
        for idx, spec in enumerate(specs):
            segs = temporal_spec_to_segments(cat, spec, asm, seed=500 + idx)
            issues = audit_silent_think_masks(segs)
            if issues:
                raise RuntimeError(f"Silent think mask audit failed: {issues}")
            sample = build_training_sample(f"v3_{cat}_{idx}", task_type, segs)
            extra_records.append(json.dumps(asdict(sample), ensure_ascii=False))

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_root / "mixed_s3_train.jsonl"
    all_lines = [*base_lines, *extra_records]
    out_jsonl.write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    # Verify zero silent </think> mask leaks across entire v3 corpus
    leaks = 0
    total_tokens = 0
    active_tokens = 0
    for ln in all_lines:
        rec = json.loads(ln)
        leaks += count_unmasked_silent_think_close(rec["input_ids"], rec["loss_mask"], tok)
        total_tokens += len(rec["input_ids"])
        active_tokens += sum(1 for m in rec["loss_mask"] if m)

    manifest = {
        "source_v2_count": len(base_lines),
        "added_no_recall_honesty": 18,
        "added_env_input_boundary": 18,
        "total_samples": len(all_lines),
        "total_tokens": total_tokens,
        "active_loss_tokens": active_tokens,
        "silent_think_mask_leaks": leaks,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repair silent </think> loss masks and build temporal_v3")
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--v2-dir", default="datasets/temporal_v2")
    parser.add_argument("--v3-dir", default="datasets/temporal_v3")
    args = parser.parse_args(list(argv) if argv is not None else None)

    tok = RwkvWorldTokenizer(args.vocab_path)
    v2_dir = Path(args.v2_dir)
    r_only = repair_jsonl_silent_think_masks(v2_dir / "temporal_only.jsonl", v2_dir / "temporal_only.jsonl", tok)
    r_mixed = repair_jsonl_silent_think_masks(v2_dir / "mixed_s3_train.jsonl", v2_dir / "mixed_s3_train.jsonl", tok)
    v3_manifest = export_temporal_v3(
        repaired_v2_mixed=v2_dir / "mixed_s3_train.jsonl",
        out_dir=args.v3_dir,
        vocab_path=args.vocab_path,
    )
    print(json.dumps({"temporal_only": r_only, "mixed_s3_train": r_mixed, "temporal_v3": v3_manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
