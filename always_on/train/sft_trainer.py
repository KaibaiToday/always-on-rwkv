"""Cloud SFT/LoRA trainer wrapper and pure-Python batch-mask dry-run validator (§10.3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler, Tokenizer, Utf8ByteTokenizer
from always_on.train.cloud_runner import load_train_config
from always_on.train.dataset import PackedSequence, build_training_sample, pack_bfd
from always_on.train.synth import TaskType, synthesize_trajectory, validate_trajectory


@dataclass(frozen=True)
class SFTBatch:
    """Padded mini-batch ready for SFT forward/backward."""

    input_ids: tuple[tuple[int, ...], ...]
    labels: tuple[tuple[int, ...], ...]
    position_ids: tuple[tuple[int, ...], ...]
    attention_mask: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class SFTDryRunReport:
    """Summary of a local zero-GPU SFT batch collation & mask check."""

    stage: str
    batch_count: int
    total_tokens: int
    active_loss_tokens: int
    boundary_resets_verified: int
    passed: bool


def collate_packed_batches(
    packed: Sequence[PackedSequence],
    *,
    batch_size: int = 2,
    pad_token_id: int = 0,
) -> list[SFTBatch]:
    """Collate PackedSequences into padded SFTBatches with label=-100 on padding."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    batches: list[SFTBatch] = []
    for start in range(0, len(packed), batch_size):
        chunk = packed[start : start + batch_size]
        max_len = max(len(p.input_ids) for p in chunk)
        b_in: list[tuple[int, ...]] = []
        b_lbl: list[tuple[int, ...]] = []
        b_pos: list[tuple[int, ...]] = []
        b_att: list[tuple[int, ...]] = []

        for p in chunk:
            pad_n = max_len - len(p.input_ids)
            b_in.append(p.input_ids + (pad_token_id,) * pad_n)
            b_lbl.append(p.labels + (-100,) * pad_n)
            b_pos.append(p.position_ids + (0,) * pad_n)
            b_att.append((1,) * len(p.input_ids) + (0,) * pad_n)

        batches.append(
            SFTBatch(
                input_ids=tuple(b_in),
                labels=tuple(b_lbl),
                position_ids=tuple(b_pos),
                attention_mask=tuple(b_att),
            )
        )
    return batches


def dry_run_sft_epoch(
    *,
    train_config_path: str | Path,
    stage: str = "S1",
    samples_per_task: int = 3,
    batch_size: int = 2,
    tokenizer: Tokenizer | None = None,
) -> SFTDryRunReport:
    """Validate an entire SFT stage's synthesis, BFD packing, and batch collation locally."""
    cfg = load_train_config(train_config_path)
    stage_cfg = cfg["curriculum"][stage]
    max_length = int(stage_cfg["max_length"])
    tasks: Sequence[TaskType] = tuple(stage_cfg.get("tasks", ("T1",)))

    tok = tokenizer if tokenizer is not None else Utf8ByteTokenizer()
    asm = StreamAssembler(tokenizer=tok)

    samples = []
    for task in tasks:
        for seed in range(samples_per_task):
            segs = synthesize_trajectory(task, asm, seed=seed)
            assert validate_trajectory(segs) == []
            samples.append(build_training_sample(f"{stage}_{task}_{seed}", task, segs))

    packed = pack_bfd(samples, max_length=max_length)
    batches = collate_packed_batches(packed, batch_size=batch_size)

    total_toks = sum(sum(row) for b in batches for row in b.attention_mask)
    active_loss = sum(1 for b in batches for row in b.labels for lbl in row if lbl != -100)
    resets = sum(p.position_ids.count(0) for p in packed)
    expected_resets = sum(len(p.sample_ids) for p in packed)

    return SFTDryRunReport(
        stage=stage,
        batch_count=len(batches),
        total_tokens=total_toks,
        active_loss_tokens=active_loss,
        boundary_resets_verified=resets,
        passed=(resets == expected_resets and 0 < active_loss < total_toks),
    )


def build_peft_lora_config(train_config_path: str | Path) -> Any:
    """Construct peft.LoraConfig from YAML (lazy import for cloud GPU)."""
    cfg = load_train_config(train_config_path)
    lora_cfg = cfg["lora"]
    from peft import LoraConfig, TaskType as PeftTaskType  # type: ignore[import-not-found]

    return LoraConfig(
        task_type=PeftTaskType.CAUSAL_LM,
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
    )
