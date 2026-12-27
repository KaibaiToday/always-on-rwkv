"""Perception adapters (TextAdapter, SensorAdapter) and EnvAggregator (§4.2)."""

from __future__ import annotations

from typing import Sequence

from always_on.core.protocol import EnvEvent, InputEvent, sanitize_text
from always_on.runtime.bus import InputBus, ObsPriority


class TextAdapter:
    """Normalizes user text (single message or streaming chunks) into InputBus."""

    def __init__(self, bus: InputBus, src: str = "user") -> None:
        self.bus = bus
        self.src = src
        self._next_id = 1

    def push_text(
        self,
        text: str,
        now: float,
        *,
        final: bool = True,
        needs_recall: bool = True,
    ) -> InputEvent:
        """Emit a user InputEvent onto the InputBus."""
        cleaned = sanitize_text(text)
        ev = InputEvent(
            src=self.src,
            event_id=self._next_id,
            pri=int(ObsPriority.USER),
            text=cleaned,
            final=final,
        )
        self._next_id += 1
        self.bus.push(
            ev,
            priority=int(ObsPriority.USER),
            src=self.src,
            timestamp=now,
            needs_recall=needs_recall,
        )
        return ev


class SensorAdapter:
    """Threshold + hysteresis + debounce sensor adapter (§4.2)."""

    def __init__(
        self,
        name: str,
        bus: InputBus,
        *,
        high_threshold: float,
        low_threshold: float,
        min_interval_s: float = 0.3,
        unit: str = "",
    ) -> None:
        if low_threshold > high_threshold:
            raise ValueError("low_threshold must be <= high_threshold for hysteresis")
        self.name = name
        self.bus = bus
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.min_interval_s = min_interval_s
        self.unit = unit

        self._active = False
        self._last_emit_ts: float | None = None
        self._next_id = 1

    @property
    def active(self) -> bool:
        return self._active

    def observe(self, value: float, now: float) -> str | None:
        """Process a numeric sensor reading.

        Returns summary string for EnvAggregator if threshold state changed or
        periodic summary is emitted; pushes InputEvent on rising edge past high_threshold.
        """
        summary: str | None = None
        if not self._active and value >= self.high_threshold:
            self._active = True
            summary = f"{self.name}:{value:.1f}{self.unit}↑"
            if self._last_emit_ts is None or (now - self._last_emit_ts) >= self.min_interval_s:
                ev = InputEvent(
                    src=self.name,
                    event_id=self._next_id,
                    pri=int(ObsPriority.SENSOR),
                    text=summary,
                )
                self._next_id += 1
                self._last_emit_ts = now
                self.bus.push(
                    ev,
                    priority=int(ObsPriority.SENSOR),
                    src=self.name,
                    timestamp=now,
                    needs_recall=False,
                )
        elif self._active and value <= self.low_threshold:
            self._active = False
            summary = f"{self.name}:{value:.1f}{self.unit}↓"
        return summary


class EnvAggregator:
    """Maintains t / dt / idle / tok / since_memo counters and renders <env .../>."""

    def __init__(self, start_time: float = 0.0) -> None:
        self.last_env_ts: float = start_time
        self.last_input_ts: float = start_time
        self.tokens_since_env: int = 0
        self.tokens_since_memo: int = 0
        self._changes: list[str] = []
        self._budget: str | None = None
        self._note: str | None = None

    def on_tokens_generated(self, n: int = 1) -> None:
        self.tokens_since_env += n
        self.tokens_since_memo += n

    def on_external_input(self, now: float) -> None:
        self.last_input_ts = now

    def on_memo_saved(self) -> None:
        self.tokens_since_memo = 0

    def add_change(self, ch: str) -> None:
        if ch:
            self._changes.append(ch)

    def add_changes(self, changes: Sequence[str]) -> None:
        for ch in changes:
            self.add_change(ch)

    def set_budget(self, budget: str | None) -> None:
        self._budget = budget

    def set_note(self, note: str | None) -> None:
        self._note = note

    def render(self, now: float, wall_clock_str: str) -> EnvEvent:
        """Render an EnvEvent snapshot and reset per-env deltas."""
        dt = max(0.0, now - self.last_env_ts)
        idle = max(0.0, now - self.last_input_ts)
        ch_str = ";".join(self._changes) if self._changes else None

        ev = EnvEvent(
            t=wall_clock_str,
            dt=dt,
            idle=idle,
            tok=self.tokens_since_env,
            since_memo=self.tokens_since_memo,
            ch=ch_str,
            budget=self._budget,
            note=self._note,
        )
        self.last_env_ts = now
        self.tokens_since_env = 0
        self._changes.clear()
        self._note = None
        return ev
