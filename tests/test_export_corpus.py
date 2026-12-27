"""Tests for scripts/export_training_corpus.py."""

import json
from pathlib import Path

from scripts.export_training_corpus import main


def test_export_training_corpus_rwkv_and_utf8(tmp_path: Path) -> None:
    out_rwkv = tmp_path / "rwkv_corpus"
    rc = main(
        [
            "--output-dir",
            str(out_rwkv),
            "--samples-per-task",
            "3",
            "--max-length",
            "1024",
            "--tokenizer",
            "rwkv",
        ]
    )
    assert rc == 0
    stats = json.loads((out_rwkv / "stats.json").read_text(encoding="utf-8"))
    assert stats["sample_count"] == 15  # 5 tasks * 3
    assert 0.0 < stats["loss_token_ratio"] < 1.0
    assert stats["packing_efficiency"] > 0.0
    assert (out_rwkv / "corpus_t1_t5.jsonl").exists()
    assert (out_rwkv / "packed_bfd.jsonl").exists()
