"""Sampling helpers and suffix-matching ForbiddenPhraseMask (ARCHITECTURE.md §2.3-5)."""

from __future__ import annotations

from typing import Sequence

from always_on.core.protocol import FORBIDDEN_IN_TOOL, FORBIDDEN_PHRASES


class ForbiddenPhraseMask:
    """Suffix-matching mask preventing model generation of orchestrator-only tags (I3).

    Standalone '<' (e.g. 'a < b') remains allowed; only completions that would
    form a forbidden prefix such as '<env', '<input', '<recall', '<tool_result',
    '<abort' (or '<tool' when inside <tool>) are blocked.
    """

    def __init__(
        self,
        forbidden: Sequence[str] = FORBIDDEN_PHRASES,
        forbidden_in_tool: Sequence[str] = FORBIDDEN_IN_TOOL,
    ) -> None:
        self.forbidden = tuple(forbidden)
        self.forbidden_in_tool = tuple(forbidden_in_tool)

    def _active_phrases(self, in_tool: bool) -> tuple[str, ...]:
        if in_tool:
            return self.forbidden + self.forbidden_in_tool
        return self.forbidden

    def blocked_prefixes(self, recent_text: str, in_tool: bool = False) -> list[str]:
        """Return remaining suffixes of forbidden phrases whose proper prefix matches recent_text."""
        blocked: list[str] = []
        for phrase in self._active_phrases(in_tool):
            max_k = min(len(recent_text), len(phrase) - 1)
            for k in range(1, max_k + 1):
                if recent_text.endswith(phrase[:k]):
                    blocked.append(phrase[k:])
        return blocked

    def is_token_allowed(
        self,
        recent_text: str,
        candidate_text: str,
        in_tool: bool = False,
    ) -> bool:
        """Return True iff appending candidate_text does not complete any forbidden phrase."""
        if not candidate_text:
            return True
        combined = recent_text + candidate_text
        for phrase in self._active_phrases(in_tool):
            if phrase in combined and phrase not in recent_text:
                return False
        return True
