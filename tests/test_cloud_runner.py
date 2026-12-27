"""Unit tests for Cloud A100 LoRA config and bundle manifest generator."""

from pathlib import Path
import pytest

from always_on.train.cloud_runner import (
    find_latest_checkpoint,
    load_train_config,
    prepare_cloud_bundle,
)

ROOT = Path(__file__).resolve().parents[1]


def test_cloud_lora_config_and_bundle_generation(tmp_path: Path) -> None:
    cfg_path = ROOT / "configs" / "train_lora_a100.yaml"
    cfg = load_train_config(cfg_path)
    assert cfg["training"]["wrapped_packing"] is False
    assert cfg["lora"]["r"] == 32

    manifest = prepare_cloud_bundle(
        train_config_path=cfg_path,
        stage="S2",
        output_dir=tmp_path / "cloud_out",
        samples_per_task=3,
    )
    assert manifest.stage == "S2"
    assert manifest.sample_count == 9  # 3 tasks (T2, T3, T5) * 3
    assert manifest.packed_count >= 1
    assert Path(manifest.dataset_path).exists()
    assert manifest.resume_checkpoint is None

    # Create fake checkpoints and verify auto-resume picks highest step
    ckpt_root = Path(manifest.checkpoint_dir)
    (ckpt_root / "checkpoint-200").mkdir(parents=True)
    (ckpt_root / "checkpoint-600").mkdir(parents=True)
    assert find_latest_checkpoint(ckpt_root) == str(ckpt_root / "checkpoint-600")


def test_wrapped_packing_true_is_rejected(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("training:\n  wrapped_packing: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="wrapped_packing=True is forbidden"):
        load_train_config(bad_cfg)
