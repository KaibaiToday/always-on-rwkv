"""Tests for S4 GRPO/DAPO + S5 RAFT closed-loop training engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from always_on.train.cloud_runner import load_train_config
from always_on.train.dataset import PackedSequence, load_samples_jsonl
from always_on.train.grpo_raft_engine import (
    RolloutSample,
    SyntheticGRPORolloutBackend,
    parse_grpo_raft_config,
    run_grpo_raft_loop,
)
from scripts import cloud_grpo_rollout

ROOT = Path(__file__).resolve().parents[1]


class _SpyGRPOBackend(SyntheticGRPORolloutBackend):
    def __init__(self) -> None:
        super().__init__()
        self.sampled_rounds: list[int] = []

    def sample_rollouts(self, round_idx: int, batch_size: int) -> list[RolloutSample]:
        self.sampled_rounds.append(round_idx)
        return super().sample_rollouts(round_idx, batch_size)


def test_parse_grpo_raft_config() -> None:
    cfg = load_train_config(ROOT / "configs" / "train_lora_a100.yaml")
    s4_cfg = parse_grpo_raft_config(cfg, rounds=3, raft_top_fraction=0.6)
    assert s4_cfg.base_model == "fla-hub/rwkv7-1.5B-world"
    assert s4_cfg.max_length == 16384
    assert s4_cfg.kl_coef == 0.02
    assert s4_cfg.rollout_batch == 32
    assert s4_cfg.rounds == 3
    assert s4_cfg.raft_top_fraction == 0.6


def test_grpo_raft_loop_dry_run_skips_updates(tmp_path: Path) -> None:
    spy = _SpyGRPOBackend()
    out_dir = tmp_path / "grpo_dry"
    summary = run_grpo_raft_loop(
        train_config_path=ROOT / "configs" / "train_lora_a100.yaml",
        output_dir=out_dir,
        rounds=2,
        rollout_batch_override=8,
        dry_run=True,
        backend=spy,
    )
    assert summary["dry_run"] is True
    assert summary["rounds_completed"] == 2
    assert spy.sampled_rounds == [0, 1]
    assert spy.grpo_steps == []
    assert spy.raft_steps == []
    assert (out_dir / "grpo_raft_manifest.json").exists()
    assert (out_dir / "round_0_raft_train.jsonl").exists()


def test_grpo_raft_loop_executes_updates_and_filters_gated_samples(tmp_path: Path) -> None:
    spy = _SpyGRPOBackend()
    out_dir = tmp_path / "grpo_live"
    summary = run_grpo_raft_loop(
        train_config_path=ROOT / "configs" / "train_lora_a100.yaml",
        output_dir=out_dir,
        rounds=2,
        rollout_batch_override=8,
        raft_top_fraction=0.5,
        dry_run=False,
        backend=spy,
    )
    assert summary["dry_run"] is False
    assert len(spy.grpo_steps) == 2
    assert len(spy.raft_steps) == 2

    r0 = summary["rounds"][0]
    assert r0["group_size"] == 8
    assert r0["hard_gated_fraction"] == 0.25
    assert r0["raft_accepted"] >= 1
    assert r0["raft_rejected"] >= 2
    assert r0["raft_packed"] >= 1

    reloaded = load_samples_jsonl(r0["raft_dataset_path"])
    assert len(reloaded) == r0["raft_accepted"]


def test_cloud_grpo_rollout_cli_with_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_grpo"
    json_out = tmp_path / "cli_grpo.json"
    rc = cloud_grpo_rollout.main(
        [
            "--config",
            str(ROOT / "configs" / "train_lora_a100.yaml"),
            "--output-dir",
            str(out_dir),
            "--rounds",
            "2",
            "--dry-run",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["count"] == 3
    assert data["grpo_raft"]["rounds_completed"] == 2
    assert (out_dir / "grpo_raft_manifest.json").exists()
