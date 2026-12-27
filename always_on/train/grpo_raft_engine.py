"""S4 GRPO/DAPO + S5 RAFT closed-loop training engine (§10.3 & §11.3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Protocol, Sequence

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.train.cloud_runner import load_train_config
from always_on.train.dataset import PackedSequence, export_samples_jsonl
from always_on.train.grpo_trainer import compute_group_advantages, dapo_clipped_objective
from always_on.train.raft_loop import RaftCandidate, select_raft_round
from always_on.train.rewards import RewardOutcome
from always_on.train.synth import TaskType, synthesize_trajectory


@dataclass(frozen=True)
class GRPORaftConfig:
    """Resolved S4 GRPO + S5 RAFT hyperparameters."""

    base_model: str
    max_length: int
    kl_coef: float
    rollout_batch: int
    clip_low: float
    clip_high: float
    raft_top_fraction: float
    raft_min_reward: float
    rounds: int


@dataclass(frozen=True)
class RolloutSample:
    """Single on-policy rollout paired with policy ratio and KL divergence."""

    candidate: RaftCandidate
    policy_ratio: float = 1.0
    kl_div: float = 0.0


@dataclass(frozen=True)
class RoundReport:
    """Per-round summary of GRPO advantage scoring and RAFT rejection sampling."""

    round_idx: int
    group_size: int
    mean_reward: float
    std_reward: float
    hard_gated_fraction: float
    dapo_objective: float
    raft_accepted: int
    raft_rejected: int
    raft_packed: int
    raft_mean_reward: float
    raft_dataset_path: str | None


class GRPORolloutBackend(Protocol):
    """Pluggable rollout + policy-update backend for zero-GPU local testing and A100 runs."""

    def sample_rollouts(self, round_idx: int, batch_size: int) -> Sequence[RolloutSample]: ...

    def apply_grpo_step(
        self,
        round_idx: int,
        advantages: Sequence[float],
        objective: float,
        samples: Sequence[RolloutSample],
    ) -> dict[str, Any]: ...

    def apply_raft_sft(
        self,
        round_idx: int,
        packed_sequences: Sequence[PackedSequence],
        output_dir: Path,
    ) -> dict[str, Any]: ...


class SyntheticGRPORolloutBackend:
    """Deterministic zero-GPU rollout backend synthesizing valid + gated T1-T5 trajectories."""

    def __init__(self) -> None:
        self._asm = StreamAssembler(Utf8ByteTokenizer())
        self.grpo_steps: list[dict[str, Any]] = []
        self.raft_steps: list[dict[str, Any]] = []

    def sample_rollouts(self, round_idx: int, batch_size: int) -> list[RolloutSample]:
        tasks: tuple[TaskType, ...] = ("T1", "T2", "T3", "T4", "T5")
        out: list[RolloutSample] = []
        for idx in range(batch_size):
            task = tasks[idx % len(tasks)]
            seed = round_idx * 100 + idx
            segs = synthesize_trajectory(task, self._asm, seed=seed)
            if idx % 4 == 3:
                outcome = RewardOutcome(tags_valid=False, checklist_score=0.0)
                ratio = 1.15
                kl = 0.04
            elif idx % 2 == 0:
                outcome = RewardOutcome(
                    tags_valid=True,
                    checklist_score=0.95,
                    timely_reply=True,
                    silence_correct=True,
                    recall_used_correctly=True,
                )
                ratio = 1.05
                kl = 0.01
            else:
                outcome = RewardOutcome(
                    tags_valid=True,
                    checklist_score=0.65,
                    timely_reply=True,
                    premature_interrupts=1,
                    think_leak_rate=0.05,
                )
                ratio = 0.96
                kl = 0.02

            out.append(
                RolloutSample(
                    candidate=RaftCandidate(
                        sample_id=f"r{round_idx}_{task}_{idx}",
                        task_type=task,
                        segments=segs,
                        outcome=outcome,
                    ),
                    policy_ratio=ratio,
                    kl_div=kl,
                )
            )
        return out

    def apply_grpo_step(
        self,
        round_idx: int,
        advantages: Sequence[float],
        objective: float,
        samples: Sequence[RolloutSample],
    ) -> dict[str, Any]:
        info = {
            "round_idx": round_idx,
            "updated_samples": len(samples),
            "objective": objective,
            "mean_abs_adv": round(sum(abs(a) for a in advantages) / max(1, len(advantages)), 6),
        }
        self.grpo_steps.append(info)
        return info

    def apply_raft_sft(
        self,
        round_idx: int,
        packed_sequences: Sequence[PackedSequence],
        output_dir: Path,
    ) -> dict[str, Any]:
        info = {
            "round_idx": round_idx,
            "packed_batches": len(packed_sequences),
            "output_dir": str(output_dir),
        }
        self.raft_steps.append(info)
        return info


def parse_grpo_raft_config(
    cfg: dict[str, Any],
    *,
    rounds: int = 2,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    raft_top_fraction: float = 0.5,
    raft_min_reward: float = 0.0,
) -> GRPORaftConfig:
    """Parse S4 GRPO + S5 RAFT settings from `configs/train_lora_a100.yaml`."""
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    s4 = cfg["curriculum"]["S4"]
    return GRPORaftConfig(
        base_model=str(cfg["model"]["base_id"]),
        max_length=int(s4["max_length"]),
        kl_coef=float(s4.get("kl_coef", 0.02)),
        rollout_batch=int(s4.get("rollout_batch", 32)),
        clip_low=clip_low,
        clip_high=clip_high,
        raft_top_fraction=raft_top_fraction,
        raft_min_reward=raft_min_reward,
        rounds=rounds,
    )


def run_grpo_raft_loop(
    *,
    train_config_path: str | Path,
    output_dir: str | Path,
    rounds: int = 2,
    rollout_batch_override: int | None = None,
    raft_top_fraction: float = 0.5,
    raft_min_reward: float = 0.0,
    dry_run: bool = False,
    backend: GRPORolloutBackend | None = None,
) -> dict[str, Any]:
    """Execute S4 GRPO/DAPO scoring + S5 RAFT rejection-sampling & BFD export loop."""
    cfg = load_train_config(train_config_path)
    s4_cfg = parse_grpo_raft_config(
        cfg,
        rounds=rounds,
        raft_top_fraction=raft_top_fraction,
        raft_min_reward=raft_min_reward,
    )
    batch_size = rollout_batch_override if rollout_batch_override is not None else s4_cfg.rollout_batch
    if batch_size < 1:
        raise ValueError("rollout_batch must be >= 1")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    active_backend: GRPORolloutBackend = backend if backend is not None else SyntheticGRPORolloutBackend()

    round_reports: list[RoundReport] = []
    for round_idx in range(s4_cfg.rounds):
        rollouts = active_backend.sample_rollouts(round_idx, batch_size)
        if not rollouts:
            raise ValueError(f"Backend returned empty rollouts on round {round_idx}")

        grpo_stats = compute_group_advantages([r.candidate.outcome for r in rollouts])
        dapo_obj = dapo_clipped_objective(
            ratios=[r.policy_ratio for r in rollouts],
            advantages=grpo_stats.advantages,
            kl_divs=[r.kl_div for r in rollouts],
            clip_low=s4_cfg.clip_low,
            clip_high=s4_cfg.clip_high,
            kl_coef=s4_cfg.kl_coef,
        )

        if not dry_run:
            active_backend.apply_grpo_step(round_idx, grpo_stats.advantages, dapo_obj, rollouts)

        raft_sel = select_raft_round(
            [r.candidate for r in rollouts],
            max_length=s4_cfg.max_length,
            top_fraction=s4_cfg.raft_top_fraction,
            min_reward=s4_cfg.raft_min_reward,
        )

        raft_dataset_path: str | None = None
        if raft_sel.accepted_samples:
            ds_path = out_root / f"round_{round_idx}_raft_train.jsonl"
            export_samples_jsonl(raft_sel.accepted_samples, ds_path)
            raft_dataset_path = str(ds_path)

        if not dry_run and raft_sel.packed_sequences:
            active_backend.apply_raft_sft(round_idx, raft_sel.packed_sequences, out_root)

        round_reports.append(
            RoundReport(
                round_idx=round_idx,
                group_size=grpo_stats.group_size,
                mean_reward=grpo_stats.mean_reward,
                std_reward=grpo_stats.std_reward,
                hard_gated_fraction=grpo_stats.hard_gated_fraction,
                dapo_objective=dapo_obj,
                raft_accepted=len(raft_sel.accepted_samples),
                raft_rejected=raft_sel.rejected_count,
                raft_packed=len(raft_sel.packed_sequences),
                raft_mean_reward=raft_sel.mean_accepted_reward,
                raft_dataset_path=raft_dataset_path,
            )
        )

    manifest_path = out_root / "grpo_raft_manifest.json"
    summary: dict[str, Any] = {
        "config": asdict(s4_cfg),
        "dry_run": dry_run,
        "rounds_completed": len(round_reports),
        "rounds": [asdict(r) for r in round_reports],
        "manifest_path": str(manifest_path),
    }
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
