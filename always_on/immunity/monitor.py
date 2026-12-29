"""Immunity Monitor: tracks repetition, novelty, think_leak, state_norm, surprise_z (§8.1)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence


class ImmunityLevel(IntEnum):
    """Escalating immunity intervention levels (§8.2)."""

    OK = 0
    L0_SAMPLING = 1
    L1_ENV_NOTE = 2
    L2_ROLLBACK = 3
    L3_SOFT_RESET = 4
    L4_HARD_RESTART = 5


@dataclass(frozen=True)
class ImmunityMetrics:
    """Snapshot of all monitored runtime health indicators."""

    rep4: float
    novelty: float
    tool_rate: int
    think_leak: float
    seg_len: int
    tool_len: int
    state_norm_drift: float
    surprise_z: float
    recall_hit: float
    suspicious_input: bool
    nan_detected: bool


_THINK_LEAK_PHRASES: tuple[str, ...] = (
    "我想",
    "我应该",
    "让我想想",
    "我需要思考",
    "我在想",
    "先想想",
)


def compute_rep4(token_ids: Sequence[int]) -> float:
    """Compute fraction of repeated 4-grams in `token_ids` (§8.1)."""
    n = len(token_ids)
    if n < 4:
        return 0.0
    total = n - 3
    grams = [tuple(token_ids[i : i + 4]) for i in range(total)]
    unique = len(set(grams))
    return (total - unique) / total


def compute_think_leak(text: str) -> float:
    """Return 1.0 if `text` contains meta-reasoning leak phrases, else 0.0 (§8.1)."""
    if not text:
        return 0.0
    return 1.0 if any(phrase in text for phrase in _THINK_LEAK_PHRASES) else 0.0


class ImmunityMonitor:
    """Computes real-time stability metrics and determines required ImmunityLevel."""

    def __init__(
        self,
        *,
        rep4_warn: float = 0.15,
        rep4_danger: float = 0.30,
        novelty_warn: float = 0.35,
        novelty_danger: float = 0.25,
        think_leak_warn: float = 0.05,
        state_norm_drift_warn: float = 0.30,
        tool_rate_warn: int = 6,
        tool_rate_danger: int = 12,
        seg_len_warn: int = 2000,
        seg_len_danger: int = 8000,
        tool_len_warn: int = 200,
        tool_len_danger: int = 512,
        surprise_danger_z: float = 4.0,
    ) -> None:
        self.rep4_warn = rep4_warn
        self.rep4_danger = rep4_danger
        self.novelty_warn = novelty_warn
        self.novelty_danger = novelty_danger
        self.think_leak_warn = think_leak_warn
        self.state_norm_drift_warn = state_norm_drift_warn
        self.tool_rate_warn = tool_rate_warn
        self.tool_rate_danger = tool_rate_danger
        self.seg_len_warn = seg_len_warn
        self.seg_len_danger = seg_len_danger
        self.tool_len_warn = tool_len_warn
        self.tool_len_danger = tool_len_danger
        self.surprise_danger_z = surprise_danger_z

        self._rep_window: deque[int] = deque(maxlen=256)
        self._novelty_window: deque[int] = deque(maxlen=4)
        self._novelty_flags: deque[bool] = deque(maxlen=64)
        self._seen_4grams: set[tuple[int, int, int, int]] = set()
        self._tool_timestamps: deque[float] = deque()
        self._output_leak_flags: deque[bool] = deque(maxlen=20)
        self._recall_hits: deque[bool] = deque(maxlen=50)

        self._seg_len = 0
        self._tool_len = 0
        self._baseline_state_norm: float | None = None
        self._latest_state_norm_drift: float = 0.0
        self._latest_surprise_z: float = 0.0
        self._suspicious_input: bool = False
        self._nan_detected: bool = False

        self._consecutive_l0: int = 0
        self._consecutive_l2: int = 0
        self._consecutive_l3: int = 0

    def observe_token(
        self,
        token_id: int,
        *,
        seg_len: int = 0,
        tool_len: int = 0,
        state_norm: float | None = None,
    ) -> None:
        """Update token-level repetition, novelty, segment length, and state norm."""
        self._rep_window.append(token_id)
        self._novelty_window.append(token_id)
        if len(self._novelty_window) == 4:
            gram = tuple(self._novelty_window)
            is_new = gram not in self._seen_4grams
            self._seen_4grams.add(gram)
            self._novelty_flags.append(is_new)
        self._seg_len = seg_len
        self._tool_len = tool_len

        if state_norm is not None:
            if state_norm != state_norm:  # NaN check
                self._nan_detected = True
            else:
                if self._baseline_state_norm is None or self._baseline_state_norm == 0.0:
                    self._baseline_state_norm = state_norm
                    self._latest_state_norm_drift = 0.0
                else:
                    self._latest_state_norm_drift = (
                        abs(state_norm - self._baseline_state_norm) / self._baseline_state_norm
                    )

    def observe_output(self, text: str, now: float) -> None:
        """Record a <tool> output for tool_rate and think_leak monitoring."""
        self._tool_timestamps.append(now)
        while self._tool_timestamps and (now - self._tool_timestamps[0]) > 60.0:
            self._tool_timestamps.popleft()

        leaked = compute_think_leak(text) > 0.0
        self._output_leak_flags.append(leaked)

    def observe_surprise(self, z_score: float) -> None:
        """Record surprise z-score.

        Per §8.1: high surprise_z (>4) flags suspicious_input for alerting ONLY;
        it must never trigger cognitive intervention on its own.
        """
        self._latest_surprise_z = z_score
        self._suspicious_input = z_score > self.surprise_danger_z

    def observe_recall(self, hit: bool) -> None:
        self._recall_hits.append(hit)

    def observe_nan(self) -> None:
        self._nan_detected = True

    def clear_after_reset(self) -> None:
        """Reset transient loop/drift state after L2/L3/L4 recovery."""
        self._rep_window.clear()
        self._novelty_window.clear()
        self._novelty_flags.clear()
        self._seen_4grams.clear()
        self._seg_len = 0
        self._tool_len = 0
        self._baseline_state_norm = None
        self._latest_state_norm_drift = 0.0
        self._nan_detected = False
        self._consecutive_l0 = 0
        self._consecutive_l2 = 0
        self._consecutive_l3 = 0

    def _compute_rep4(self) -> float:
        return compute_rep4(list(self._rep_window))

    def _compute_novelty(self) -> float:
        if not self._novelty_flags:
            return 1.0
        return sum(1 for flag in self._novelty_flags if flag) / len(self._novelty_flags)

    def metrics(self, now: float) -> ImmunityMetrics:
        while self._tool_timestamps and (now - self._tool_timestamps[0]) > 60.0:
            self._tool_timestamps.popleft()

        think_leak = (
            sum(1 for f in self._output_leak_flags if f) / len(self._output_leak_flags)
            if self._output_leak_flags
            else 0.0
        )
        recall_hit = (
            sum(1 for h in self._recall_hits if h) / len(self._recall_hits)
            if self._recall_hits
            else 1.0
        )
        return ImmunityMetrics(
            rep4=self._compute_rep4(),
            novelty=self._compute_novelty(),
            tool_rate=len(self._tool_timestamps),
            think_leak=think_leak,
            seg_len=self._seg_len,
            tool_len=self._tool_len,
            state_norm_drift=self._latest_state_norm_drift,
            surprise_z=self._latest_surprise_z,
            recall_hit=recall_hit,
            suspicious_input=self._suspicious_input,
            nan_detected=self._nan_detected,
        )

    def level(self, now: float) -> ImmunityLevel:
        """Compute current required ImmunityLevel from metrics."""
        m = self.metrics(now)
        if m.nan_detected:
            return ImmunityLevel.L4_HARD_RESTART

        danger = (
            m.rep4 > self.rep4_danger
            or m.state_norm_drift > self.state_norm_drift_warn
            or m.seg_len > self.seg_len_danger
            or m.tool_len > self.tool_len_danger
        )
        if danger:
            self._consecutive_l2 += 1
            if self._consecutive_l2 >= 3:
                self._consecutive_l3 += 1
                if self._consecutive_l3 >= 2:
                    return ImmunityLevel.L4_HARD_RESTART
                return ImmunityLevel.L3_SOFT_RESET
            return ImmunityLevel.L2_ROLLBACK

        warn = (
            m.rep4 >= self.rep4_warn
            or (len(self._novelty_flags) >= 16 and m.novelty < self.novelty_danger)
            or m.tool_rate > self.tool_rate_warn
            or m.seg_len >= self.seg_len_warn
        )
        if warn:
            self._consecutive_l0 += 1
            if self._consecutive_l0 >= 3:
                return ImmunityLevel.L1_ENV_NOTE
            return ImmunityLevel.L0_SAMPLING

        self._consecutive_l0 = 0
        self._consecutive_l2 = 0
        self._consecutive_l3 = 0
        return ImmunityLevel.OK
