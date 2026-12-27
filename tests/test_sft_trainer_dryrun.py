"""Unit tests for SFT batch collation and zero-GPU dry-run validator."""

from pathlib import Path

from always_on.train.sft_trainer import dry_run_sft_epoch

ROOT = Path(__file__).resolve().parents[1]


def test_dry_run_sft_epoch_s1_and_s2() -> None:
    cfg = ROOT / "configs" / "train_lora_a100.yaml"
    rep_s1 = dry_run_sft_epoch(train_config_path=cfg, stage="S1", samples_per_task=4, batch_size=2)
    assert rep_s1.passed is True
    assert rep_s1.batch_count >= 1
    assert rep_s1.boundary_resets_verified == 4
    assert 0 < rep_s1.active_loss_tokens < rep_s1.total_tokens

    rep_s2 = dry_run_sft_epoch(train_config_path=cfg, stage="S2", samples_per_task=2, batch_size=2)
    assert rep_s2.passed is True
    assert rep_s2.boundary_resets_verified == 6
