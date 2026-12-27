"""Single source-of-truth StreamAssembler shared by train / sim / online (P7, §10.5).

Pure Python, zero heavy dependencies. Produces exact text, token_ids, content_span
(for prefill NLL surprise), and loss_mask (for SFT / RL training).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

from always_on.core.protocol import (
    DEFAULT_SYSTEM_PROMPT,
    MEMO_KEYS,
    TAG_ABORT,
    TAG_GOAL_CLOSE,
    TAG_GOAL_OPEN,
    TAG_MEMO_CLOSE,
    TAG_MEMO_OPEN,
    TAG_SYSTEM_CLOSE,
    TAG_SYSTEM_OPEN,
    TAG_THINK_CLOSE,
    TAG_THINK_OPEN,
    TAG_TOOL_CLOSE,
    TAG_TOOL_OPEN,
    EnvEvent,
    InputEvent,
    RecallEvent,
    RecallItem,
    SegmentKind,
    ToolResultEvent,
    sanitize_text,
)


class Tokenizer(Protocol):
    """Minimal tokenizer contract decoupled from transformers/rwkv libraries."""

    def encode(self, text: str) -> list[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...


class Utf8ByteTokenizer:
    """Deterministic zero-dependency tokenizer (1 byte = 1 token) for local tests/mock."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: Sequence[int]) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")


@dataclass(frozen=True)
class AssembledSegment:
    """Tokenized stream segment with exact surprise span and training loss mask."""

    kind: SegmentKind
    text: str
    token_ids: tuple[int, ...]
    content_span: tuple[int, int] | None
    loss_mask: tuple[bool, ...]
    truncated: bool = False

    def __post_init__(self) -> None:
        if len(self.token_ids) != len(self.loss_mask):
            raise ValueError("token_ids and loss_mask must have identical length")


class StreamAssembler:
    """Canonical token stream assembler for preamble, observations, and model segments."""

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        max_input_tokens: int = 512,
        max_recall_tokens: int = 256,
        max_recall_item_tokens: int = 128,
        max_tool_chars: int = 800,
    ) -> None:
        self._tok: Tokenizer = tokenizer if tokenizer is not None else Utf8ByteTokenizer()
        self.max_input_tokens = max_input_tokens
        self.max_recall_tokens = max_recall_tokens
        self.max_recall_item_tokens = max_recall_item_tokens
        self.max_tool_chars = max_tool_chars

    @property
    def tokenizer(self) -> Tokenizer:
        return self._tok

    def _truncate_text_to_tokens(self, text: str, max_tokens: int) -> tuple[str, list[int], bool]:
        ids = self._tok.encode(text)
        if len(ids) <= max_tokens:
            return text, ids, False
        clipped_ids = ids[:max_tokens]
        clipped_text = self._tok.decode(clipped_ids)
        return clipped_text, clipped_ids, True

    # ------------------------------------------------------------------
    # Orchestrator-injected segments (all loss_mask = False, Invariant I3)
    # ------------------------------------------------------------------

    def render_preamble(
        self,
        goal: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> AssembledSegment:
        text = (
            f"{TAG_SYSTEM_OPEN}{sanitize_text(system_prompt)}{TAG_SYSTEM_CLOSE}\n"
            f"{TAG_GOAL_OPEN}{sanitize_text(goal)}{TAG_GOAL_CLOSE}\n"
        )
        ids = tuple(self._tok.encode(text))
        return AssembledSegment(
            kind=SegmentKind.PREAMBLE,
            text=text,
            token_ids=ids,
            content_span=None,
            loss_mask=(False,) * len(ids),
        )

    def open_think(self) -> AssembledSegment:
        """Orchestrator-injected <think> opening tag (loss-masked per §10.2)."""
        ids = tuple(self._tok.encode(TAG_THINK_OPEN))
        return AssembledSegment(
            kind=SegmentKind.THINK,
            text=TAG_THINK_OPEN,
            token_ids=ids,
            content_span=None,
            loss_mask=(False,) * len(ids),
        )

    def close_think(self) -> AssembledSegment:
        """Orchestrator-forced </think> closing tag on preemption (loss-masked per §10.2)."""
        ids = tuple(self._tok.encode(TAG_THINK_CLOSE))
        return AssembledSegment(
            kind=SegmentKind.THINK,
            text=TAG_THINK_CLOSE,
            token_ids=ids,
            content_span=None,
            loss_mask=(False,) * len(ids),
        )

    def render_env(self, event: EnvEvent) -> AssembledSegment:
        text = event.render() + "\n"
        ids = tuple(self._tok.encode(text))
        return AssembledSegment(
            kind=SegmentKind.ENV,
            text=text,
            token_ids=ids,
            content_span=None,
            loss_mask=(False,) * len(ids),
        )

    def render_input(self, event: InputEvent) -> AssembledSegment:
        clean_body = sanitize_text(event.text)
        body_text, body_ids, was_truncated = self._truncate_text_to_tokens(
            clean_body, self.max_input_tokens
        )
        effective = InputEvent(
            src=event.src,
            event_id=event.event_id,
            pri=event.pri,
            text=body_text,
            final=event.final,
            truncated=event.truncated or was_truncated,
        )
        open_str = effective.open_tag()
        close_str = effective.close_tag() + "\n"

        open_ids = self._tok.encode(open_str)
        close_ids = self._tok.encode(close_str)
        full_ids = tuple(open_ids + body_ids + close_ids)
        span = (len(open_ids), len(open_ids) + len(body_ids))

        return AssembledSegment(
            kind=SegmentKind.INPUT,
            text=f"{open_str}{body_text}{close_str}",
            token_ids=full_ids,
            content_span=span,
            loss_mask=(False,) * len(full_ids),
            truncated=effective.truncated,
        )

    def render_recall(
        self,
        query: str,
        items: Sequence[RecallItem],
        budget_tokens: int | None = None,
    ) -> AssembledSegment | None:
        """Render verbatim episodic log entries within token budget (I8, §7.3).

        Returns None if no items fit or items is empty.
        """
        if not items:
            return None

        budget = self.max_recall_tokens if budget_tokens is None else budget_tokens
        kept_items: list[RecallItem] = []
        rendered_lines: list[str] = []
        used_tokens = 0
        any_truncated = False

        for item in items:
            raw_line = item.render_line()
            clipped_line, line_ids, item_trunc = self._truncate_text_to_tokens(
                raw_line, self.max_recall_item_tokens
            )
            # Account for newline separator when appending beyond the first line
            extra = 1 if rendered_lines else 0
            if used_tokens + len(line_ids) + extra > budget:
                any_truncated = True
                break
            kept_items.append(item)
            rendered_lines.append(clipped_line)
            used_tokens += len(line_ids) + extra
            any_truncated = any_truncated or item_trunc

        if not kept_items:
            return None

        event = RecallEvent(query=query, items=tuple(kept_items))
        open_str = event.open_tag()
        body_str = "\n".join(rendered_lines)
        close_str = event.close_tag() + "\n"

        open_ids = self._tok.encode(open_str)
        body_ids = self._tok.encode(body_str)
        close_ids = self._tok.encode(close_str)
        full_ids = tuple(open_ids + body_ids + close_ids)
        span = (len(open_ids), len(open_ids) + len(body_ids))

        return AssembledSegment(
            kind=SegmentKind.RECALL,
            text=f"{open_str}{body_str}{close_str}",
            token_ids=full_ids,
            content_span=span,
            loss_mask=(False,) * len(full_ids),
            truncated=any_truncated,
        )

    def render_tool_result(self, event: ToolResultEvent) -> AssembledSegment:
        text = event.render() + "\n"
        ids = tuple(self._tok.encode(text))
        return AssembledSegment(
            kind=SegmentKind.TOOL_RESULT,
            text=text,
            token_ids=ids,
            content_span=None,
            loss_mask=(False,) * len(ids),
            truncated=event.truncated,
        )

    def render_abort(self) -> AssembledSegment:
        text = f"{TAG_ABORT}\n"
        ids = tuple(self._tok.encode(text))
        return AssembledSegment(
            kind=SegmentKind.ABORT,
            text=text,
            token_ids=ids,
            content_span=None,
            loss_mask=(False,) * len(ids),
        )

    # ------------------------------------------------------------------
    # Model-generated segments (used in training / simulation, §10.2)
    # ------------------------------------------------------------------

    def render_think_body(self, text: str, forced_close: bool = False) -> AssembledSegment:
        """Render a <think>...</think> block with exact training loss mask.

        Per §10.2: <think> open tag is orchestrator-injected (mask=False);
        think body is model-generated (mask=True); </think> is mask=False if forced
        by preemption, mask=True if model-closed.
        """
        clean_body = sanitize_text(text)
        open_ids = self._tok.encode(TAG_THINK_OPEN)
        body_ids = self._tok.encode(clean_body)
        close_ids = self._tok.encode(TAG_THINK_CLOSE)

        full_ids = tuple(open_ids + body_ids + close_ids)
        mask = (
            (False,) * len(open_ids)
            + (True,) * len(body_ids)
            + (not forced_close,) * len(close_ids)
        )
        return AssembledSegment(
            kind=SegmentKind.THINK,
            text=f"{TAG_THINK_OPEN}{clean_body}{TAG_THINK_CLOSE}",
            token_ids=full_ids,
            content_span=(len(open_ids), len(open_ids) + len(body_ids)),
            loss_mask=mask,
        )

    def render_tool(self, text: str) -> AssembledSegment:
        """Render model-generated <tool>plain text</tool> (I7, full loss_mask=True)."""
        clean_body = sanitize_text(text)
        truncated = len(clean_body) > self.max_tool_chars
        if truncated:
            clean_body = clean_body[: self.max_tool_chars]
        full_text = f"{TAG_TOOL_OPEN}{clean_body}{TAG_TOOL_CLOSE}"
        open_ids = self._tok.encode(TAG_TOOL_OPEN)
        body_ids = self._tok.encode(clean_body)
        close_ids = self._tok.encode(TAG_TOOL_CLOSE)
        full_ids = tuple(open_ids + body_ids + close_ids)
        return AssembledSegment(
            kind=SegmentKind.TOOL,
            text=full_text,
            token_ids=full_ids,
            content_span=(len(open_ids), len(open_ids) + len(body_ids)),
            loss_mask=(True,) * len(full_ids),
            truncated=truncated,
        )

    def render_memo(self, fields: Mapping[str, str]) -> AssembledSegment:
        """Render model-generated <memo> in canonical line-based key: value format (§7.2)."""
        lines: list[str] = []
        seen: set[str] = set()
        for key in MEMO_KEYS:
            val = sanitize_text(fields.get(key, "")).replace("\r", " ").replace("\n", " ").strip()
            lines.append(f"{key}: {val}")
            seen.add(key)
        for key, raw_val in fields.items():
            if key not in seen:
                val = sanitize_text(raw_val).replace("\r", " ").replace("\n", " ").strip()
                lines.append(f"{sanitize_text(key)}: {val}")

        body = "\n".join(lines)
        full_text = f"{TAG_MEMO_OPEN}\n{body}\n{TAG_MEMO_CLOSE}"
        open_ids = self._tok.encode(f"{TAG_MEMO_OPEN}\n")
        body_ids = self._tok.encode(body)
        close_ids = self._tok.encode(f"\n{TAG_MEMO_CLOSE}")
        full_ids = tuple(open_ids + body_ids + close_ids)
        return AssembledSegment(
            kind=SegmentKind.MEMO,
            text=full_text,
            token_ids=full_ids,
            content_span=(len(open_ids), len(open_ids) + len(body_ids)),
            loss_mask=(True,) * len(full_ids),
        )
