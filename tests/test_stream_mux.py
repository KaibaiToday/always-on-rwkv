"""Unit tests for StreamMultiplexer (queue + sensor + JSONL file-tail)."""

import json
from pathlib import Path

from always_on.perception import (
    EnvAggregator,
    RawSourceEvent,
    SensorAdapter,
    StreamMultiplexer,
    TextAdapter,
)
from always_on.runtime.bus import InputBus, ObsPriority


def test_stream_multiplexer_queue_and_jsonl_tail(tmp_path: Path) -> None:
    bus = InputBus(min_source_interval_ms=0, max_interrupts_per_200ms=10)
    text_ad = TextAdapter(bus)
    env_agg = EnvAggregator(start_time=0.0)
    noise = SensorAdapter("noise", bus, high_threshold=50.0, low_threshold=40.0, unit="dB")

    mux = StreamMultiplexer(text_adapter=text_ad, env_agg=env_agg, sensors={"noise": noise})
    mux.enqueue(RawSourceEvent(kind="user", src="user", value="在吗", final=True))

    feed = tmp_path / "events.jsonl"
    feed.write_text(
        json.dumps({"kind": "sensor", "src": "noise", "value": 55.0}) + "\n",
        encoding="utf-8",
    )
    assert mux.poll_jsonl_file(feed) == 1
    # Second poll with no new lines reads 0
    assert mux.poll_jsonl_file(feed) == 0

    assert mux.drain_once(now=1.0) == 2
    assert bus.size == 2
    first = bus.pop_ready(1.0)
    second = bus.pop_ready(1.0)
    assert first is not None and first.priority == ObsPriority.USER
    assert second is not None and second.priority == ObsPriority.SENSOR

    env = env_agg.render(now=2.0, wall_clock_str="09:00:02")
    assert env.ch == "noise:55.0dB↑"
