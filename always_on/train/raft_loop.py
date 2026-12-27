"""S5 RAFT iterative rejection-sampling filter and BFD dataset builder (§10.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from always_on.core.assembler import AssembledSegment
from always_on.train.dataset import PackedSequence, TrainingSample, build_training_sample, pack_bfd
from always_on.train.rewards import RewardOutcome, compute_verifiable_reward
from always_on.train.synth import validate_trajectory


@dataclass(frozen=True)
class RaftCandidate:
    """Single rollout candidate evaluated during an S5 RAFT iteration."""

    sample_id: str
    task_type: str
    segments: Sequence[AssembledSegment]
    outcome: RewardOutcome


@dataclass(frozen=True)
class RaftSelectionResult:
    """Filtered and packed RAFT training batch for the next SFT iteration."""

    accepted_samples: tuple[TrainingSample, ...]
    packed_sequences: tuple[PackedSequence, ...]
    rejected_count: int
    mean_accepted_reward: float


def select_raft_round(
    candidates: Sequence[RaftCandidate],
    *,
    max_length: int = 4096,
    top_fraction: float = 0.5,
    min_reward: float = 0.0,
) -> RaftSelectionResult:
    """Filter valid, high-reward rollout candidates and pack via BFD."""
    if not (0.0 < top_fraction <= 1.0):
        raise ValueError("top_fraction must be in (0.0, 1.0]")

    scored: list[tuple[float, RaftCandidate]] = []
    rejected = 0

    for cand in candidates:
        if validate_trajectory(cand.segments):
            rejected += 1
            continue
        rb = compute_verifiable_reward(cand.outcome)
        if rb.hard_gated or rb.total < min_reward:
            rejected += 1
            continue
        scored.append((rb.total, cand))

    if not scored:
        return RaftSelectionResult(
            accepted_samples=(),
            packed_sequences=(),
            rejected_count=len(candidates),
            mean_accepted_reward=0.0,
        )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    keep_n = max(1, int(round(len(scored) * top_fraction)))
    kept = scored[:keep_n]
    rejected += len(scored) - keep_n

    samples = [
        build_training_sample(c.sample_id, c.task_type, c.segments)
        for _, c in kept
    ]
    packed = pack_bfd(samples, max_length=max_length)
    mean_r = sum(r for r, _ in kept) / len(kept)

    return RaftSelectionResult(
        accepted_samples=tuple(samples),
        packed_sequences=tuple(packed),
        rejected_count=rejected,
        mean_accepted_reward=round(mean_r, 4),
    )
