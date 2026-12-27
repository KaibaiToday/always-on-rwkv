"""Cloud A100 training bundle & checkpoint-resume manifest generator (§10.3 & §11.3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from always_on.core.assembler import StreamAssembler, Tokenizer, Utf8ByteTokenizer
from always_on.train.dataset import (
    TrainingSample,
    build_training_sample,
    export_samples_jsonl,
    pack_bfd,
)
from always_on.train.synth import TaskType, synthesize_trajectory, validate_trajectory


@dataclass(frozen=True)
class CloudRunManifest:
    """Self-contained cloud training manifest for Colab / A100 execution."""

    stage: str
    base_model: str
    packing: str
    wrapped_packing: bool
    max_length: int
    sample_count: int
    packed_count: int
    dataset_path: str
    checkpoint_dir: str
    resume_checkpoint: str | None


def load_train_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Training config not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Training config root must be a mapping")
    if data.get("training", {}).get("wrapped_packing", False) is True:
        raise ValueError("wrapped_packing=True is forbidden as it breaks RWKV state boundaries")
    return data


def find_latest_checkpoint(checkpoint_dir: str | Path) -> str | None:
    root = Path(checkpoint_dir)
    if not root.exists():
        return None
    ckpts = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def prepare_cloud_bundle(
    *,
    train_config_path: str | Path,
    stage: str,
    output_dir: str | Path,
    samples_per_task: int = 4,
    tokenizer: Tokenizer | None = None,
) -> CloudRunManifest:
    """Generate validated dataset, BFD packing stats, and resume manifest for `stage`."""
    cfg = load_train_config(train_config_path)
    curr = cfg["curriculum"]
    if stage not in curr:
        raise KeyError(f"Unknown curriculum stage: {stage!r}")

    stage_cfg = curr[stage]
    max_length = int(stage_cfg["max_length"])
    tasks: Sequence[TaskType] = tuple(stage_cfg.get("tasks", ("T1", "T2", "T3", "T4", "T5")))

    tok = tokenizer if tokenizer is not None else Utf8ByteTokenizer()
    asm = StreamAssembler(tokenizer=tok)
    samples: list[TrainingSample] = []
    for task in tasks:
        for seed in range(samples_per_task):
            segs = synthesize_trajectory(task, asm, seed=seed)
            violations = validate_trajectory(segs)
            if violations:
                raise ValueError(f"Synthesis failed I1-I8 validation: {violations}")
            samples.append(build_training_sample(f"{stage}_{task}_{seed}", task, segs))

    packed = pack_bfd(samples, max_length=max_length)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dataset_path = out_root / f"{stage.lower()}_train.jsonl"
    export_samples_jsonl(samples, dataset_path)

    ckpt_dir = out_root / "checkpoints" / stage.lower()
    resume_ckpt = find_latest_checkpoint(ckpt_dir)

    manifest = CloudRunManifest(
        stage=stage,
        base_model=str(cfg["model"]["base_id"]),
        packing=str(cfg["training"]["packing"]),
        wrapped_packing=bool(cfg["training"]["wrapped_packing"]),
        max_length=max_length,
        sample_count=len(samples),
        packed_count=len(packed),
        dataset_path=str(dataset_path),
        checkpoint_dir=str(ckpt_dir),
        resume_checkpoint=resume_ckpt,
    )
    (out_root / f"{stage.lower()}_manifest.json").write_text(
        json.dumps(asdict(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest
