"""Training dataset builder with exact loss_mask (-100) and BFD packing (§10.2-10.3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

from always_on.core.assembler import AssembledSegment


@dataclass(frozen=True)
class TrainingSample:
    """Single tokenized training trajectory with exact loss mask."""

    sample_id: str
    task_type: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    loss_mask: tuple[bool, ...]
    position_ids: tuple[int, ...]


@dataclass(frozen=True)
class PackedSequence:
    """BFD-packed sequence respecting state boundaries (never wrapped across samples)."""

    sample_ids: tuple[str, ...]
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    position_ids: tuple[int, ...]


def build_training_sample(
    sample_id: str,
    task_type: str,
    segments: Sequence[AssembledSegment],
) -> TrainingSample:
    """Concatenate segments into a TrainingSample where non-model tokens have label=-100."""
    input_ids: list[int] = []
    labels: list[int] = []
    loss_mask: list[bool] = []

    for seg in segments:
        for tid, mask in zip(seg.token_ids, seg.loss_mask):
            input_ids.append(tid)
            loss_mask.append(mask)
            labels.append(tid if mask else -100)

    position_ids = tuple(range(len(input_ids)))
    return TrainingSample(
        sample_id=sample_id,
        task_type=task_type,
        input_ids=tuple(input_ids),
        labels=tuple(labels),
        loss_mask=tuple(loss_mask),
        position_ids=position_ids,
    )


def pack_bfd(samples: Sequence[TrainingSample], max_length: int) -> list[PackedSequence]:
    """Best-Fit-Decreasing packing that resets position_ids at each boundary.

    Never splits or wraps a sample across two packed sequences (preserves recurrent state).
    """
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")

    sorted_samples = sorted(samples, key=lambda s: len(s.input_ids), reverse=True)
    bins: list[list[TrainingSample]] = []
    bin_rem: list[int] = []

    for sample in sorted_samples:
        slen = len(sample.input_ids)
        if slen > max_length:
            raise ValueError(f"Sample {sample.sample_id} length {slen} exceeds max_length {max_length}")

        best_idx = -1
        best_rem = max_length + 1
        for idx, rem in enumerate(bin_rem):
            if rem >= slen and (rem - slen) < best_rem:
                best_idx = idx
                best_rem = rem - slen

        if best_idx == -1:
            bins.append([sample])
            bin_rem.append(max_length - slen)
        else:
            bins[best_idx].append(sample)
            bin_rem[best_idx] -= slen

    packed: list[PackedSequence] = []
    for group in bins:
        p_sample_ids: list[str] = []
        p_input_ids: list[int] = []
        p_labels: list[int] = []
        p_pos_ids: list[int] = []
        for s in group:
            p_sample_ids.append(s.sample_id)
            p_input_ids.extend(s.input_ids)
            p_labels.extend(s.labels)
            # Reset position_ids at every sample boundary to signal state reset
            p_pos_ids.extend(range(len(s.input_ids)))
        packed.append(
            PackedSequence(
                sample_ids=tuple(p_sample_ids),
                input_ids=tuple(p_input_ids),
                labels=tuple(p_labels),
                position_ids=tuple(p_pos_ids),
            )
        )
    return packed


def export_samples_jsonl(samples: Sequence[TrainingSample], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")


def load_samples_jsonl(path: str | Path) -> list[TrainingSample]:
    in_path = Path(path)
    out: list[TrainingSample] = []
    for line in in_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        out.append(
            TrainingSample(
                sample_id=str(raw["sample_id"]),
                task_type=str(raw["task_type"]),
                input_ids=tuple(raw["input_ids"]),
                labels=tuple(raw["labels"]),
                loss_mask=tuple(raw["loss_mask"]),
                position_ids=tuple(raw["position_ids"]),
            )
        )
    return out
