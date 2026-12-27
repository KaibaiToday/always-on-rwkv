"""Unit tests for InputBus, Perception Adapters/EnvAggregator, and Outbox."""

import json
from pathlib import Path

from always_on.core.protocol import InputEvent, ToolResultEvent
from always_on.expression.outbox import Outbox
from always_on.perception.adapters import EnvAggregator, SensorAdapter, TextAdapter
from always_on.runtime.bus import InputBus, ObsPriority


def test_input_bus_priority_ordering_and_storm_limit() -> None:
    bus = InputBus(min_source_interval_ms=300, max_interrupts_per_200ms=1)

    bus.push(InputEvent(src="noise", event_id=1, pri=2, text="45dB"), priority=ObsPriority.SENSOR, src="noise", timestamp=1.0)
    bus.push(ToolResultEvent(status="delivered", event_id=1), priority=ObsPriority.TOOL_RESULT, src="outbox", timestamp=1.0)
    bus.push(InputEvent(src="user", event_id=2, pri=0, text="hi"), priority=ObsPriority.USER, src="user", timestamp=1.0, needs_recall=True)

    # First pop at t=1.0 must be USER (priority 0)
    first = bus.pop_ready(1.0)
    assert first is not None
    assert first.priority == ObsPriority.USER
    assert first.needs_recall is True

    # Storm limit blocks immediate second pop within 200ms
    assert bus.pop_ready(1.05) is None

    # After 200ms, next pop is TOOL_RESULT (priority 1)
    second = bus.pop_ready(1.25)
    assert second is not None
    assert second.priority == ObsPriority.TOOL_RESULT

    # After another >200ms, SENSOR (priority 2) pops
    third = bus.pop_ready(1.50)
    assert third is not None
    assert third.priority == ObsPriority.SENSOR


def test_input_bus_sensor_debounce_coalesces_to_env() -> None:
    bus = InputBus(min_source_interval_ms=300, max_interrupts_per_200ms=5)
    bus.push(InputEvent(src="temp", event_id=1, pri=2, text="31C"), priority=ObsPriority.SENSOR, src="temp", timestamp=1.0)
    # Second sensor from same src while first is queued coalesces
    bus.push(InputEvent(src="temp", event_id=2, pri=2, text="32C"), priority=ObsPriority.SENSOR, src="temp", timestamp=1.1)

    assert bus.size == 1
    assert bus.pop_ready(1.0) is not None

    # Within 300ms of pop, another reading from same src coalesces
    bus.push(InputEvent(src="temp", event_id=3, pri=2, text="33C"), priority=ObsPriority.SENSOR, src="temp", timestamp=1.2)
    assert bus.size == 0
    changes = bus.drain_coalesced_changes()
    assert changes == ["temp:32C", "temp:33C"]


def test_text_sensor_adapters_and_env_aggregator() -> None:
    bus = InputBus()
    text_ad = TextAdapter(bus)
    ev1 = text_ad.push_text("在吗", now=1.0, final=False)
    ev2 = text_ad.push_text("？", now=1.3, final=True)
    assert ev1.final is False
    assert ev2.final is True
    assert ev2.event_id == 2

    sensor = SensorAdapter("noise", bus, high_threshold=50.0, low_threshold=40.0, unit="dB")
    assert sensor.observe(45.0, 2.0) is None
    assert sensor.active is False
    up = sensor.observe(55.0, 2.1)
    assert up == "noise:55.0dB↑"
    assert sensor.active is True
    # Hysteresis: 45.0 does not clear active
    assert sensor.observe(45.0, 2.2) is None
    assert sensor.active is True
    down = sensor.observe(38.0, 2.3)
    assert down == "noise:38.0dB↓"
    assert sensor.active is False

    env_agg = EnvAggregator(start_time=0.0)
    env_agg.on_tokens_generated(37)
    env_agg.on_external_input(5.0)
    env_agg.add_change("noise:55.0dB↑")
    env_agg.set_note("stale")
    env = env_agg.render(now=10.0, wall_clock_str="14:03:21")
    assert env.dt == 10.0
    assert env.idle == 5.0
    assert env.tok == 37
    assert env.ch == "noise:55.0dB↑"
    assert env.note == "stale"
    # Second render resets tok and note
    env2 = env_agg.render(now=11.0, wall_clock_str="14:03:22")
    assert env2.tok == 0
    assert env2.note is None


def test_outbox_validation_rate_limit_dedup_and_audit(tmp_path: Path) -> None:
    delivered: list[str] = []
    audit_path = tmp_path / "outbox_audit.jsonl"
    outbox = Outbox(
        min_interval_s=2.0,
        max_per_minute=12,
        max_chars=10,
        dedup_similarity=0.9,
        dedup_window=5,
        idempotency_window_s=5.0,
        audit_log_path=audit_path,
        sink=delivered.append,
    )

    # Empty text
    assert outbox.send("  \n ", now=1.0, event_id=1).status == "empty"

    # Normal delivery + truncation
    r1 = outbox.send("1234567890ABCD", now=2.0, event_id=2)
    assert r1.status == "delivered"
    assert r1.truncated is True
    assert delivered == ["1234567890"]

    # Idempotency hit within 5s for identical truncated text
    r_idem = outbox.send("1234567890", now=2.5, event_id=3)
    assert r_idem.status == "duplicate"

    # Rate limit (< 2.0s since t=2.0)
    r_rate = outbox.send("完全不同的内容", now=3.0, event_id=4)
    assert r_rate.status == "rejected"
    assert r_rate.reason == "rate_limit"

    # Similarity dedup after idempotency window (t=8.0 > 2.0+5.0)
    r_sim = outbox.send("1234567890", now=8.0, event_id=5)
    assert r_sim.status == "rejected"
    assert r_sim.reason == "duplicate"

    # Different text succeeds at t=9.0
    r2 = outbox.send("你好世界", now=10.5, event_id=6)
    assert r2.status == "delivered"
    assert len(delivered) == 2

    lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 6
    assert lines[0]["status"] == "empty"
    assert lines[1]["status"] == "delivered"
