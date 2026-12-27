"""Tests for 5-layer Executive + HFRwkv7Worker live eval script (--dry-run)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import eval_live_executive

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_eval_live_executive_dry_run(tmp_path: Path) -> None:
    out_json = tmp_path / "live_exec.json"
    rc = eval_live_executive.main(
        [
            "--config",
            str(ROOT / "configs" / "train_lora_l4.yaml"),
            "--vocab-path",
            str(VOCAB),
            "--log-dir",
            str(tmp_path / "exec_logs"),
            "--steps-per-turn",
            "40",
            "--dry-run",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["dry_run"] is True
    assert data["delivered_count"] == 2
    assert data["passed"] is True
