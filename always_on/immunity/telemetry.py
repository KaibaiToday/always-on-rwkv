"""Rolling JSONL immunity telemetry writer and anomaly summary analyzer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from always_on.immunity.monitor import ImmunityLevel, ImmunityMetrics


@dataclass(frozen=True)
class TelemetrySummary:
    """Aggregated summary over a telemetry JSONL log."""

    record_count: int
    max_rep4: float
    min_novelty: float
    max_think_leak: float
    suspicious_input_count: int
    nan_count: int
    interventions_by_level: dict[str, int]


class TelemetryLogger:
    """Appends structured immunity metrics and intervention events to JSONL."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def record(
        self,
        *,
        now: float,
        metrics: ImmunityMetrics,
        level: ImmunityLevel,
        action: str | None = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "t": now,
            "level": level.name,
            "action": action,
            **asdict(metrics),
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_telemetry(path: str | Path) -> TelemetrySummary:
    """Analyze a telemetry JSONL log and return peak anomaly statistics."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Telemetry log not found: {p}")

    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return TelemetrySummary(
            record_count=0,
            max_rep4=0.0,
            min_novelty=1.0,
            max_think_leak=0.0,
            suspicious_input_count=0,
            nan_count=0,
            interventions_by_level={},
        )

    by_level: dict[str, int] = {}
    for r in rows:
        lvl = str(r.get("level", "OK"))
        if lvl != "OK":
            by_level[lvl] = by_level.get(lvl, 0) + 1

    return TelemetrySummary(
        record_count=len(rows),
        max_rep4=max(float(r["rep4"]) for r in rows),
        min_novelty=min(float(r["novelty"]) for r in rows),
        max_think_leak=max(float(r["think_leak"]) for r in rows),
        suspicious_input_count=sum(1 for r in rows if r.get("suspicious_input")),
        nan_count=sum(1 for r in rows if r.get("nan_detected")),
        interventions_by_level=by_level,
    )
