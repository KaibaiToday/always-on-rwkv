"""Tests for the unified S0-S5 curriculum dry-run orchestrator."""

from __future__ import annotations

from pathlib import Path

from always_on.train.curriculum import CurriculumSummary, run_curriculum_dry_run


def test_curriculum_dry_run_all_stages_ready() -> None:
    cfg_path = Path("configs/train_lora_a100.yaml")
    summary = run_curriculum_dry_run(cfg_path)
    assert isinstance(summary, CurriculumSummary)
    assert summary.s0_passed is True
    assert summary.s1_report.passed is True
    assert summary.s2_report.passed is True
    assert summary.s3_report.passed is True
    assert summary.s4_stats.group_size == 4
    assert summary.s4_stats.hard_gated_fraction == 0.25
    assert len(summary.s5_selection.accepted_samples) >= 1
    assert summary.all_ready is True
