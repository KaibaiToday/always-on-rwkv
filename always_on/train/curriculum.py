"""Unified S0-S5 curriculum dry-run orchestrator (§10.3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.eval.scenarios import run_full_bench
from always_on.train.grpo_trainer import GRPOBatchStats, compute_group_advantages
from always_on.train.raft_loop import RaftCandidate, RaftSelectionResult, select_raft_round
from always_on.train.rewards import RewardOutcome
from always_on.train.sft_trainer import SFTDryRunReport, dry_run_sft_epoch
from always_on.train.synth import synthesize_trajectory


@dataclass(frozen=True)
class CurriculumSummary:
    """End-to-end readiness summary across curriculum stages S0-S5."""

    s0_passed: bool
    s1_report: SFTDryRunReport
    s2_report: SFTDryRunReport
    s3_report: SFTDryRunReport
    s4_stats: GRPOBatchStats
    s5_selection: RaftSelectionResult
    all_ready: bool


def run_curriculum_dry_run(train_config_path: str | Path) -> CurriculumSummary:
    """Run an offline dry-run verification across all curriculum stages S0-S5."""
    s0_tracks = run_full_bench()
    s0_passed = bool(s0_tracks) and all(track.passed for track in s0_tracks)

    s1_report = dry_run_sft_epoch(
        train_config_path=train_config_path,
        stage="S1",
        samples_per_task=2,
        batch_size=2,
    )
    s2_report = dry_run_sft_epoch(
        train_config_path=train_config_path,
        stage="S2",
        samples_per_task=2,
        batch_size=2,
    )
    s3_report = dry_run_sft_epoch(
        train_config_path=train_config_path,
        stage="S3",
        samples_per_task=2,
        batch_size=2,
    )

    s4_outcomes = [
        RewardOutcome(tags_valid=True, checklist_score=1.0, timely_reply=True, silence_correct=True),
        RewardOutcome(tags_valid=True, checklist_score=0.75, timely_reply=True, premature_interrupts=1),
        RewardOutcome(tags_valid=True, checklist_score=0.4, timely_reply=False, silence_correct=False),
        RewardOutcome(tags_valid=False, checklist_score=0.0),
    ]
    s4_stats = compute_group_advantages(s4_outcomes)

    assembler = StreamAssembler(Utf8ByteTokenizer())
    candidates = [
        RaftCandidate(
            sample_id=f"raft_{task_type}",
            task_type=task_type,
            segments=synthesize_trajectory(task_type, assembler, seed=idx),
            outcome=RewardOutcome(
                tags_valid=True,
                checklist_score=0.95 - 0.1 * idx,
                timely_reply=True,
                silence_correct=True,
            ),
        )
        for idx, task_type in enumerate(("T1", "T2", "T3"))
    ]
    s5_selection = select_raft_round(
        candidates,
        max_length=4096,
        top_fraction=0.7,
        min_reward=0.0,
    )

    all_ready = (
        s0_passed
        and s1_report.passed
        and s2_report.passed
        and s3_report.passed
        and s4_stats.group_size == len(s4_outcomes)
        and len(s5_selection.accepted_samples) >= 1
    )

    return CurriculumSummary(
        s0_passed=s0_passed,
        s1_report=s1_report,
        s2_report=s2_report,
        s3_report=s3_report,
        s4_stats=s4_stats,
        s5_selection=s5_selection,
        all_ready=all_ready,
    )
