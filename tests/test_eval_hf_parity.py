"""Tests for RWKV-7 prefill vs eager parity check script (--dry-run)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import eval_hf_parity

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_eval_hf_parity_dry_run(tmp_path: Path) -> None:
    out_json = tmp_path / "parity.json"
    rc = eval_hf_parity.main(
        [
            "--config",
            str(ROOT / "configs" / "train_lora_l4.yaml"),
            "--vocab-path",
            str(VOCAB),
            "--dry-run",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["dry_run"] is True
    assert data["passed"] is True
    assert data["token_count"] > 5
