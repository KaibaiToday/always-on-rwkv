"""Dry-run tests for cloud A100 SFT, GRPO, and checkpoint verification scripts."""

import json
from pathlib import Path

from scripts import cloud_grpo_rollout, cloud_sft_lora, verify_hf_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def test_cloud_scripts_dry_run(tmp_path: Path) -> None:
    ckpt_json = tmp_path / "ckpt.json"
    rc_ckpt = verify_hf_checkpoint.main(
        [
            "--hf-dir",
            str(tmp_path / "missing_hf"),
            "--weights",
            str(tmp_path / "missing.safetensors"),
            "--dry-run",
            "--json-out",
            str(ckpt_json),
        ]
    )
    assert rc_ckpt == 0
    ckpt_data = json.loads(ckpt_json.read_text(encoding="utf-8"))
    assert ckpt_data["ready"] is False
    assert len(ckpt_data["missing_hf_files"]) == 3

    sft_out = tmp_path / "sft_bundle"
    rc_sft = cloud_sft_lora.main(
        [
            "--config",
            str(ROOT / "configs" / "train_lora_a100.yaml"),
            "--stage",
            "S1",
            "--output-dir",
            str(sft_out),
            "--samples-per-task",
            "2",
            "--dry-run",
        ]
    )
    assert rc_sft == 0
    assert (sft_out / "s1_manifest.json").exists()
    assert (sft_out / "s1_train.jsonl").exists()

    grpo_json = tmp_path / "grpo.json"
    rc_grpo = cloud_grpo_rollout.main(["--dry-run", "--json-out", str(grpo_json)])
    assert rc_grpo == 0
    grpo_data = json.loads(grpo_json.read_text(encoding="utf-8"))
    assert grpo_data["count"] == 3
    assert grpo_data["hard_gated_count"] == 1
