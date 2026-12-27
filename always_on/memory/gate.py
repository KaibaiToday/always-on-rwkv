"""Value Gate for classifying user corrections, repeats, and preferences (§7.4)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
from typing import Literal, Sequence

DEFAULT_CORRECTION_KEYWORDS: tuple[str, ...] = (
    "不对",
    "错了",
    "不是这样",
    "应该是",
    "别这样",
    "重来",
)
DEFAULT_PREFERENCE_KEYWORDS: tuple[str, ...] = (
    "记住",
    "以后",
    "我喜欢",
    "别再",
)


@dataclass(frozen=True)
class GateDecision:
    """Routing decision for an external user message."""

    event: Literal["none", "correction", "repeat", "preference"]
    should_log_candidate: bool
    route_to_memo: bool


class ValueGate:
    """Guards L3 candidate pool against poisoning and routes preferences to <memo>."""

    def __init__(
        self,
        *,
        correction_keywords: Sequence[str] = DEFAULT_CORRECTION_KEYWORDS,
        preference_keywords: Sequence[str] = DEFAULT_PREFERENCE_KEYWORDS,
        repeat_similarity: float = 0.8,
        candidates_log_path: str | Path | None = None,
    ) -> None:
        self.correction_keywords = tuple(correction_keywords)
        self.preference_keywords = tuple(preference_keywords)
        self.repeat_similarity = repeat_similarity
        self.candidates_log_path = (
            Path(candidates_log_path) if candidates_log_path is not None else None
        )
        self._recent_inputs: deque[str] = deque(maxlen=10)

    def _log_candidate(self, record: dict[str, object]) -> None:
        if self.candidates_log_path is None:
            return
        self.candidates_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.candidates_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def evaluate(
        self,
        text: str,
        *,
        now: float,
        state_snapshot_id: str = "",
    ) -> GateDecision:
        """Classify user text and route to memo or isolated L3 candidate pool."""
        is_pref = any(kw in text for kw in self.preference_keywords)
        is_corr = any(kw in text for kw in self.correction_keywords)
        is_repeat = any(
            SequenceMatcher(None, text, prev).ratio() > self.repeat_similarity
            for prev in self._recent_inputs
        )
        self._recent_inputs.append(text)

        if is_pref:
            # Facts & explicit preferences go to memory layer (<memo>), never weight pool
            return GateDecision(event="preference", should_log_candidate=False, route_to_memo=True)

        if is_corr:
            self._log_candidate(
                {
                    "t": now,
                    "event": "correction",
                    "text": text,
                    "state_snapshot_id": state_snapshot_id,
                }
            )
            return GateDecision(event="correction", should_log_candidate=True, route_to_memo=False)

        if is_repeat:
            self._log_candidate(
                {
                    "t": now,
                    "event": "repeat",
                    "text": text,
                    "state_snapshot_id": state_snapshot_id,
                }
            )
            return GateDecision(event="repeat", should_log_candidate=True, route_to_memo=False)

        return GateDecision(event="none", should_log_candidate=False, route_to_memo=False)
