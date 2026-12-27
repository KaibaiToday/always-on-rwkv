"""Priority-ordered InputBus with per-source debouncing and storm rate-limiting (§4.3 & §3.4)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
import heapq
from typing import Any


class ObsPriority(IntEnum):
    """Observation injection priorities (lower value = higher priority)."""

    USER = 0
    TOOL_RESULT = 1
    SENSOR = 2
    RECALL = 3
    ENV = 4


@dataclass(order=True)
class QueuedObservation:
    """Heap-ordered observation item."""

    priority: int
    seq: int
    timestamp: float = field(compare=False)
    src: str = field(compare=False)
    event: Any = field(compare=False)
    needs_recall: bool = field(default=False, compare=False)


class InputBus:
    """Priority queue with per-source debounce/coalescing and storm rate-limiting."""

    def __init__(
        self,
        min_source_interval_ms: int = 300,
        max_interrupts_per_200ms: int = 1,
    ) -> None:
        self.min_source_interval_s = min_source_interval_ms / 1000.0
        self.max_interrupts_per_200ms = max_interrupts_per_200ms

        self._heap: list[QueuedObservation] = []
        self._seq: int = 0
        self._last_pop_by_src: dict[str, float] = {}
        self._recent_interrupts: deque[float] = deque()
        self._coalesced_changes: list[str] = []

    @property
    def size(self) -> int:
        return len(self._heap)

    def push(
        self,
        event: Any,
        *,
        priority: int,
        src: str,
        timestamp: float,
        needs_recall: bool = False,
    ) -> None:
        """Push an observation onto the priority queue.

        For high-frequency SENSOR events within the per-source debounce window,
        coalesce into a pending change summary for <env ch=...> instead of flooding.
        """
        if priority == ObsPriority.SENSOR:
            last_t = self._last_pop_by_src.get(src)
            if last_t is not None and (timestamp - last_t) < self.min_source_interval_s:
                text = getattr(event, "text", str(event))
                self._coalesced_changes.append(f"{src}:{text}")
                return
            # Also coalesce if another SENSOR from same src is already queued
            for item in self._heap:
                if item.priority == ObsPriority.SENSOR and item.src == src:
                    text = getattr(event, "text", str(event))
                    self._coalesced_changes.append(f"{src}:{text}")
                    return

        self._seq += 1
        heapq.heappush(
            self._heap,
            QueuedObservation(
                priority=int(priority),
                seq=self._seq,
                timestamp=timestamp,
                src=src,
                event=event,
                needs_recall=needs_recall,
            ),
        )

    def _storm_limited(self, now: float) -> bool:
        while self._recent_interrupts and (now - self._recent_interrupts[0]) > 0.2:
            self._recent_interrupts.popleft()
        return len(self._recent_interrupts) >= self.max_interrupts_per_200ms

    def peek_ready(self, now: float) -> QueuedObservation | None:
        """Return the highest-priority ready observation without popping, or None."""
        if not self._heap or self._storm_limited(now):
            return None
        top = self._heap[0]
        if top.timestamp > now:
            return None
        return top

    def pop_ready(self, now: float) -> QueuedObservation | None:
        """Pop the highest-priority ready observation if not storm-limited."""
        if self._storm_limited(now):
            return None

        # Find earliest ready item; since heap is ordered by (priority, seq),
        # check top item first (standard case). If top has timestamp > now,
        # temporarily hold future items aside to see if an earlier ready item exists.
        deferred: list[QueuedObservation] = []
        chosen: QueuedObservation | None = None
        while self._heap:
            cand = heapq.heappop(self._heap)
            if cand.timestamp <= now:
                chosen = cand
                break
            deferred.append(cand)
        for item in deferred:
            heapq.heappush(self._heap, item)

        if chosen is not None:
            self._last_pop_by_src[chosen.src] = now
            self._recent_interrupts.append(now)
        return chosen

    def drain_coalesced_changes(self) -> list[str]:
        """Return and clear coalesced overflow/debounced changes for <env ch=...>."""
        out = list(self._coalesced_changes)
        self._coalesced_changes.clear()
        return out
