"""Streaming fault-tolerant segment parser (ARCHITECTURE.md §6.1, Invariants I1, I2, I6, I7).

Incremental token-by-token state machine: OUTSIDE -> THINK -> TOOL / MEMO -> OUTSIDE.
Handles multi-byte UTF-8 tokens cleanly, enforces atomic segment tracking,
absorbs nested <tool>/<memo> tags via outermost pairing, and supports <abort/>.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Sequence

from always_on.core.assembler import Tokenizer, Utf8ByteTokenizer
from always_on.core.protocol import (
    TAG_MEMO_CLOSE,
    TAG_MEMO_OPEN,
    TAG_THINK_CLOSE,
    TAG_THINK_OPEN,
    TAG_TOOL_CLOSE,
    TAG_TOOL_OPEN,
)


class ParserState(str, Enum):
    """Current segment state of the model output stream."""

    OUTSIDE = "outside"
    THINK = "think"
    TOOL = "tool"
    MEMO = "memo"


@dataclass(frozen=True)
class ParsedToolEvent:
    """Outcome of a closed or aborted <tool> segment."""

    status: Literal["ok", "empty", "aborted"]
    text: str


def _find_earliest(text: str, needles: tuple[str, ...]) -> tuple[int, str] | None:
    """Return (index, needle) for the earliest matching needle in text, or None."""
    best_idx = -1
    best_needle = ""
    for needle in needles:
        idx = text.find(needle)
        if idx != -1 and (best_idx == -1 or idx < best_idx):
            best_idx = idx
            best_needle = needle
    if best_idx == -1:
        return None
    return best_idx, best_needle


class StreamParser:
    """Incremental fault-tolerant parser for model-generated token streams."""

    def __init__(self, tokenizer: Tokenizer | None = None) -> None:
        self._tok: Tokenizer = tokenizer if tokenizer is not None else Utf8ByteTokenizer()
        self._state: ParserState = ParserState.OUTSIDE
        self._buf_tokens: list[int] = []
        self._seg_token_count: int = 0

        self._tool_nesting: int = 0
        self._tool_body_parts: list[str] = []

        self._memo_nesting: int = 0
        self._memo_body_parts: list[str] = []

        self._tool_events: deque[ParsedToolEvent] = deque()
        self._completed_memos: deque[str] = deque()

    @property
    def state(self) -> ParserState:
        return self._state

    def in_think(self) -> bool:
        return self._state == ParserState.THINK

    def in_atomic_segment(self) -> bool:
        """Return True when inside <tool> or <memo> (Invariant I2: non-preemptible)."""
        return self._state in (ParserState.TOOL, ParserState.MEMO)

    def segment_token_count(self) -> int:
        """Return number of model tokens consumed in the current active segment."""
        return self._seg_token_count

    # ------------------------------------------------------------------
    # Orchestrator hooks (injected tokens skip model-token parsing)
    # ------------------------------------------------------------------

    def on_orchestrator_open_think(self) -> None:
        """Called when orchestrator injects <think>."""
        self._state = ParserState.THINK
        self._buf_tokens.clear()
        self._seg_token_count = 0

    def on_orchestrator_close_think(self) -> None:
        """Called when orchestrator forces </think> on preemption."""
        if self._state == ParserState.THINK:
            self._state = ParserState.OUTSIDE
            self._buf_tokens.clear()
            self._seg_token_count = 0

    def on_abort(self) -> None:
        """Called when orchestrator injects <abort/> on an overlong atomic segment."""
        if self._state == ParserState.TOOL:
            self._tool_events.append(ParsedToolEvent(status="aborted", text=""))
        self._state = ParserState.OUTSIDE
        self._buf_tokens.clear()
        self._seg_token_count = 0
        self._tool_nesting = 0
        self._tool_body_parts.clear()
        self._memo_nesting = 0
        self._memo_body_parts.clear()

    def reset_segment(self) -> None:
        """Reset parser back to OUTSIDE (e.g. after injection sequence completes)."""
        self._state = ParserState.OUTSIDE
        self._buf_tokens.clear()
        self._seg_token_count = 0
        self._tool_nesting = 0
        self._tool_body_parts.clear()
        self._memo_nesting = 0
        self._memo_body_parts.clear()

    # ------------------------------------------------------------------
    # Model token ingestion
    # ------------------------------------------------------------------

    def push_tokens(self, token_ids: Sequence[int]) -> None:
        for tid in token_ids:
            self.push(tid)

    def push(self, token_id: int) -> None:
        """Ingest one model-generated token and advance the state machine."""
        self._buf_tokens.append(token_id)
        if self._state != ParserState.OUTSIDE:
            self._seg_token_count += 1

        decoded = self._tok.decode(self._buf_tokens)
        consumed_any = False

        while True:
            if self._state == ParserState.OUTSIDE:
                hit = _find_earliest(decoded, (TAG_THINK_OPEN, TAG_TOOL_OPEN, TAG_MEMO_OPEN))
                if hit is None:
                    break
                idx, tag = hit
                consumed_any = True
                decoded = decoded[idx + len(tag) :]
                if tag == TAG_THINK_OPEN:
                    self._state = ParserState.THINK
                    self._seg_token_count = 0
                elif tag == TAG_TOOL_OPEN:
                    self._state = ParserState.TOOL
                    self._tool_nesting = 1
                    self._tool_body_parts.clear()
                    self._seg_token_count = 0
                else:
                    self._state = ParserState.MEMO
                    self._memo_nesting = 1
                    self._memo_body_parts.clear()
                    self._seg_token_count = 0

            elif self._state == ParserState.THINK:
                hit = _find_earliest(decoded, (TAG_THINK_CLOSE, TAG_TOOL_OPEN, TAG_MEMO_OPEN))
                if hit is None:
                    break
                idx, tag = hit
                consumed_any = True
                decoded = decoded[idx + len(tag) :]
                if tag == TAG_THINK_CLOSE:
                    self._state = ParserState.OUTSIDE
                    self._seg_token_count = 0
                elif tag == TAG_TOOL_OPEN:
                    # Fault-tolerant implicit </think>
                    self._state = ParserState.TOOL
                    self._tool_nesting = 1
                    self._tool_body_parts.clear()
                    self._seg_token_count = 0
                else:
                    # Fault-tolerant implicit </think>
                    self._state = ParserState.MEMO
                    self._memo_nesting = 1
                    self._memo_body_parts.clear()
                    self._seg_token_count = 0

            elif self._state == ParserState.TOOL:
                hit = _find_earliest(decoded, (TAG_TOOL_OPEN, TAG_TOOL_CLOSE))
                if hit is None:
                    break
                idx, tag = hit
                consumed_any = True
                self._tool_body_parts.append(decoded[:idx])
                decoded = decoded[idx + len(tag) :]
                if tag == TAG_TOOL_OPEN:
                    self._tool_nesting += 1
                else:
                    self._tool_nesting -= 1
                    if self._tool_nesting <= 0:
                        raw_text = "".join(self._tool_body_parts)
                        self._tool_body_parts.clear()
                        self._tool_nesting = 0
                        self._state = ParserState.OUTSIDE
                        self._seg_token_count = 0
                        if raw_text.strip() == "":
                            self._tool_events.append(ParsedToolEvent(status="empty", text=""))
                        else:
                            self._tool_events.append(ParsedToolEvent(status="ok", text=raw_text))

            elif self._state == ParserState.MEMO:
                hit = _find_earliest(decoded, (TAG_MEMO_OPEN, TAG_MEMO_CLOSE))
                if hit is None:
                    break
                idx, tag = hit
                consumed_any = True
                self._memo_body_parts.append(decoded[:idx])
                decoded = decoded[idx + len(tag) :]
                if tag == TAG_MEMO_OPEN:
                    self._memo_nesting += 1
                else:
                    self._memo_nesting -= 1
                    if self._memo_nesting <= 0:
                        raw_memo = "".join(self._memo_body_parts)
                        self._memo_body_parts.clear()
                        self._memo_nesting = 0
                        self._state = ParserState.OUTSIDE
                        self._seg_token_count = 0
                        self._completed_memos.append(raw_memo)

        if consumed_any:
            self._buf_tokens = self._tok.encode(decoded) if decoded else []

    # ------------------------------------------------------------------
    # Output / Memo consumption
    # ------------------------------------------------------------------

    def tool_closed(self) -> bool:
        """Return True if at least one non-empty <tool> text is ready."""
        return any(ev.status == "ok" for ev in self._tool_events)

    def has_tool_events(self) -> bool:
        """Return True if any tool event (ok, empty, or aborted) is pending."""
        return bool(self._tool_events)

    def take_tool_events(self) -> list[ParsedToolEvent]:
        """Drain and return all pending tool events in order."""
        events = list(self._tool_events)
        self._tool_events.clear()
        return events

    def take_tool_text(self) -> str | None:
        """Pop and return the oldest 'ok' tool text, or None if none available."""
        for idx, ev in enumerate(self._tool_events):
            if ev.status == "ok":
                del self._tool_events[idx]
                return ev.text
        return None

    def memo_closed(self) -> bool:
        """Return True if at least one completed <memo> body is ready."""
        return bool(self._completed_memos)

    def take_memo(self) -> str | None:
        """Pop and return the oldest completed <memo> body, or None."""
        return self._completed_memos.popleft() if self._completed_memos else None


def should_stop_generation(decoded_text: str, *, post_think_grace_chars: int = 10) -> tuple[bool, str]:
    """Unified stop boundary for turn-level eval and GRPO rollout generation.

    Stops cleanly on </tool>, </memo>, or when the model closes </think> and
    continues with non-atomic output (or exceeds grace chars) instead of opening <tool>/<memo>.
    """
    if TAG_TOOL_CLOSE in decoded_text:
        return True, "tool_closed"
    if TAG_MEMO_CLOSE in decoded_text:
        return True, "memo_closed"
    if TAG_THINK_CLOSE in decoded_text:
        after = decoded_text.split(TAG_THINK_CLOSE, 1)[1]
        if TAG_TOOL_OPEN in after or TAG_MEMO_OPEN in after:
            return False, "in_atomic"
        if "\n\n" in after:
            return True, "silent_after_think"
        stripped = after.lstrip()
        if stripped and not (TAG_TOOL_OPEN.startswith(stripped) or TAG_MEMO_OPEN.startswith(stripped)):
            return True, "silent_after_think"
        if len(after) >= post_think_grace_chars:
            return True, "silent_after_think"
    return False, "continue"
