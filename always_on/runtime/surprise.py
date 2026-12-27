"""Surprise Gate: sliding-window NLL z-score for L1 episodic memory (§4.2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SurpriseResult:
    """Outcome of evaluating an injected observation's NLL against baseline."""

    nll: float
    z_score: float
    should_write: bool
    is_danger: bool
    importance: float


class SurpriseGate:
    """Maintains a sliding baseline of prefill NLLs and gates episodic writes."""

    def __init__(
        self,
        *,
        baseline_window: int = 512,
        write_gate_z: float = 2.0,
        danger_z: float = 4.0,
        correction_bonus: float = 3.0,
    ) -> None:
        self.baseline_window = baseline_window
        self.write_gate_z = write_gate_z
        self.danger_z = danger_z
        self.correction_bonus = correction_bonus
        self._history: deque[float] = deque(maxlen=baseline_window)

    def observe(self, nll: float, *, is_correction: bool = False) -> SurpriseResult:
        """Compute z-score against prior baseline, then update baseline."""
        if len(self._history) < 2:
            z = 0.0
        else:
            mu = sum(self._history) / len(self._history)
            var = sum((x - mu) ** 2 for x in self._history) / len(self._history)
            sigma = math.sqrt(var)
            if sigma <= 1e-9:
                z = 0.0 if abs(nll - mu) <= 1e-9 else (3.0 if nll > mu else -3.0)
            else:
                z = (nll - mu) / sigma

        self._history.append(nll)
        should_write = z > self.write_gate_z
        is_danger = z > self.danger_z
        importance = min(max(z, 0.0), 5.0) + (self.correction_bonus if is_correction else 0.0)
        return SurpriseResult(
            nll=nll,
            z_score=z,
            should_write=should_write,
            is_danger=is_danger,
            importance=importance,
        )
