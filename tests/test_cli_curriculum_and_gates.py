"""Tests for `curriculum` and `gates` CLI subcommands."""

from __future__ import annotations

import json

from always_on.cli import main


def test_cli_curriculum_subcommand(capsys) -> None:
    rc = main(["curriculum", "--train-config", "configs/train_lora_a100.yaml"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["all_ready"] is True
    assert out["s0_passed"] is True
    assert out["s1_passed"] is True
    assert out["s2_passed"] is True
    assert out["s3_passed"] is True
    assert out["s4_group_size"] >= 2
    assert out["s5_accepted"] >= 1


def test_cli_gates_subcommand(capsys) -> None:
    rc = main(["gates"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True
    assert out["failed_gates"] == []
    assert all(out["checks"].values())
