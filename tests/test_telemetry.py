"""Unit tests for immunity JSONL telemetry logger and summary analyzer."""

from pathlib import Path

from always_on.immunity import (
    ImmunityLevel,
    ImmunityMetrics,
    TelemetryLogger,
    summarize_telemetry,
)


def test_telemetry_logger_and_summary(tmp_path: Path) -> None:
    log_path = tmp_path / "telemetry.jsonl"
    logger = TelemetryLogger(log_path)

    logger.record(
        now=1.0,
        level=ImmunityLevel.OK,
        metrics=ImmunityMetrics(
            rep4=0.05, novelty=0.80, tool_rate=1, think_leak=0.0, seg_len=20, tool_len=0,
            state_norm_drift=0.01, surprise_z=0.5, recall_hit=1.0, suspicious_input=False, nan_detected=False,
        ),
    )
    logger.record(
        now=2.0,
        level=ImmunityLevel.L1_ENV_NOTE,
        action="inject_env_note",
        metrics=ImmunityMetrics(
            rep4=0.22, novelty=0.20, tool_rate=2, think_leak=0.10, seg_len=2100, tool_len=0,
            state_norm_drift=0.05, surprise_z=4.5, recall_hit=0.5, suspicious_input=True, nan_detected=False,
        ),
    )

    summary = summarize_telemetry(log_path)
    assert summary.record_count == 2
    assert summary.max_rep4 == 0.22
    assert summary.min_novelty == 0.20
    assert summary.max_think_leak == 0.10
    assert summary.suspicious_input_count == 1
    assert summary.nan_count == 0
    assert summary.interventions_by_level == {"L1_ENV_NOTE": 1}
