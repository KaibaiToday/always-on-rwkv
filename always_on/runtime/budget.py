"""Hourly token & event budget controller (§5.3 & §4.4)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class BudgetStatus:
    """Current hourly quota usage and throttling recommendations."""

    gen_tokens_1h: int
    inject_tokens_1h: int
    gen_budget_low: bool
    inject_throttled: bool
    recommended_think_hz: float | None
    recommended_env_budget: str | None


class BudgetController:
    """Tracks sliding 1-hour generation and injection token budgets."""

    def __init__(
        self,
        *,
        max_gen_tokens_per_hour: int = 120_000,
        max_inject_tokens_per_hour: int = 400_000,
        low_power_think_hz: float = 2.0,
    ) -> None:
        self.max_gen_tokens_per_hour = max_gen_tokens_per_hour
        self.max_inject_tokens_per_hour = max_inject_tokens_per_hour
        self.low_power_think_hz = low_power_think_hz
        self._gen_events: deque[tuple[float, int]] = deque()
        self._inj_events: deque[tuple[float, int]] = deque()

    def _prune(self, q: deque[tuple[float, int]], now: float) -> int:
        while q and (now - q[0][0]) > 3600.0:
            q.popleft()
        return sum(n for _, n in q)

    def record_generated(self, count: int, now: float) -> None:
        if count > 0:
            self._gen_events.append((now, count))

    def record_injected(self, count: int, now: float) -> None:
        if count > 0:
            self._inj_events.append((now, count))

    def status(self, now: float) -> BudgetStatus:
        gen_1h = self._prune(self._gen_events, now)
        inj_1h = self._prune(self._inj_events, now)
        gen_low = gen_1h >= self.max_gen_tokens_per_hour
        inj_throttled = inj_1h >= self.max_inject_tokens_per_hour
        return BudgetStatus(
            gen_tokens_1h=gen_1h,
            inject_tokens_1h=inj_1h,
            gen_budget_low=gen_low,
            inject_throttled=inj_throttled,
            recommended_think_hz=self.low_power_think_hz if gen_low else None,
            recommended_env_budget="low" if gen_low else None,
        )
