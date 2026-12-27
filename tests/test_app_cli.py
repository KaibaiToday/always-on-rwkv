"""Unit tests for always_on.app.build_runtime and always_on.cli."""

import json
from pathlib import Path

from always_on.app import build_runtime
from always_on.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_build_runtime_for_local_and_cloud_configs(tmp_path: Path) -> None:
    b_local = build_runtime(
        ROOT / "configs" / "local_dev.yaml",
        scripted_text="思考</think><tool>你好</tool>",
        log_dir=tmp_path / "local_logs",
    )
    assert b_local.executive.state_mgr.ring_size <= 16

    b_cloud = build_runtime(
        ROOT / "configs" / "cloud_gpu.yaml",
        backend_override="mock",
        scripted_text="思考</think><tool>你好</tool>",
        log_dir=tmp_path / "cloud_logs",
    )
    assert b_cloud.executive.state_mgr.ring_size == 120


def test_cli_bench_run_and_inspect_log(tmp_path: Path) -> None:
    json_out = tmp_path / "bench.json"
    rc_bench = main(["bench", "--suite", "mini", "--json-out", str(json_out)])
    assert rc_bench == 0
    rows = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(rows) == 5
    assert all(r["passed"] is True for r in rows)

    log_dir = tmp_path / "run_logs"
    rc_run = main(
        [
            "run",
            "--config",
            str(ROOT / "configs" / "local_dev.yaml"),
            "--backend",
            "mock",
            "--steps",
            "30",
            "--input",
            "在吗",
            "--log-dir",
            str(log_dir),
        ]
    )
    assert rc_run == 0
    stream_log = log_dir / "stream.jsonl"
    assert stream_log.exists()

    rc_insp = main(["inspect-log", "--path", str(stream_log)])
    assert rc_insp == 0
