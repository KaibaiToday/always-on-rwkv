"""Async multi-source perception multiplexer bridging queues/files into InputBus."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

from always_on.perception.adapters import EnvAggregator, SensorAdapter, TextAdapter


@dataclass(frozen=True)
class RawSourceEvent:
    """Normalized raw event pushed from any external async source."""

    kind: Literal["user", "sensor"]
    src: str
    value: str | float
    final: bool = True


class StreamMultiplexer:
    """Multiplexes async user, sensor, and JSONL file-tail sources into Perception."""

    def __init__(
        self,
        *,
        text_adapter: TextAdapter,
        env_agg: EnvAggregator,
        sensors: dict[str, SensorAdapter] | None = None,
    ) -> None:
        self.text_adapter = text_adapter
        self.env_agg = env_agg
        self.sensors: dict[str, SensorAdapter] = dict(sensors or {})
        self._queue: asyncio.Queue[RawSourceEvent] = asyncio.Queue()
        self._file_offsets: dict[Path, int] = {}

    def register_sensor(self, adapter: SensorAdapter) -> None:
        self.sensors[adapter.name] = adapter

    def enqueue(self, event: RawSourceEvent) -> None:
        self._queue.put_nowait(event)

    def poll_jsonl_file(self, path: str | Path) -> int:
        """Read newly appended JSONL lines from `path` without blocking."""
        p = Path(path)
        if not p.exists():
            return 0
        offset = self._file_offsets.get(p, 0)
        count = 0
        with p.open("r", encoding="utf-8") as f:
            f.seek(offset)
            for line in f:
                if not line.strip():
                    continue
                row: dict[str, Any] = json.loads(line)
                kind = row.get("kind", "user")
                if kind == "sensor":
                    self.enqueue(
                        RawSourceEvent(
                            kind="sensor",
                            src=str(row["src"]),
                            value=float(row["value"]),
                        )
                    )
                else:
                    self.enqueue(
                        RawSourceEvent(
                            kind="user",
                            src=str(row.get("src", "user")),
                            value=str(row["text"]),
                            final=bool(row.get("final", True)),
                        )
                    )
                count += 1
            self._file_offsets[p] = f.tell()
        return count

    def drain_once(self, *, now: float) -> int:
        """Drain all currently queued RawSourceEvents into adapters."""
        processed = 0
        while not self._queue.empty():
            ev = self._queue.get_nowait()
            if ev.kind == "user":
                self.text_adapter.push_text(str(ev.value), now=now, final=ev.final)
            elif ev.kind == "sensor" and ev.src in self.sensors:
                summary = self.sensors[ev.src].observe(float(ev.value), now=now)
                if summary:
                    self.env_agg.add_change(summary)
            processed += 1
        return processed
