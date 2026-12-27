"""Tests for extended CLI commands: ablation, corpus, telemetry, and bench --suite 50."""

import json
from pathlib import Path

from always_on.cli import main
from always_on.immunity import ImmunityLevel, ImmunityMetrics, TelemetryLogger


def test_cli_ablation_corpus_telemetry_and_bench_50(tmp_path: Path) -> None:
    abl_md = tmp_path / "ablation.md"
    assert main(["ablation", "--md-out", str(abl_md)]) == 0
    assert "l1_l2_full" in abl_md.read_text(encoding="utf-8")

    corp_dir = tmp_path / "corpus"
    assert (
        main(
            [
                "corpus",
                "--output-dir",
                str(corp_dir),
                "--samples-per-task",
                "2",
                "--max-length",
                "1024",
                "--tokenizer",
                "utf8",
            ]
        )
        == 0
    )
    stats = json.loads((corp_dir / "stats.json").read_text(encoding="utf-8"))
    assert stats["sample_count"] == 10

    tel_path = tmp_path / "tel.jsonl"
    TelemetryLogger(tel_path).record(
        now=1.0,
        level=ImmunityLevel.OK,
        metrics=ImmunityMetrics(
            rep4=0.05, novelty=0.9, tool_rate=0, think_leak=0.0, seg_len=10, tool_len=0,
            state_norm_drift=0.0, surprise_z=0.1, recall_hit=1.0, suspicious_input=False, nan_detected=False,
        ),
    )
    assert main(["telemetry", "--path", str(tel_path)]) == 0

    bench50_json = tmp_path / "b50.json"
    assert main(["bench", "--suite", "50", "--json-out", str(bench50_json)]) == 0
    assert len(json.loads(bench50_json.read_text(encoding="utf-8"))) == 5
