"""L2 consolidation scheduler and soft-reset state rebuilder (§7.5)."""

from __future__ import annotations

from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler
from always_on.core.protocol import DEFAULT_SYSTEM_PROMPT, InputEvent


class Consolidator:
    """Determines when memo consolidation is due and executes soft resets."""

    def __init__(
        self,
        *,
        consolidate_tokens: int = 16000,
        consolidate_minutes: float = 15.0,
        recent_obs_k: int = 8,
    ) -> None:
        self.consolidate_tokens = consolidate_tokens
        self.consolidate_minutes = consolidate_minutes
        self.recent_obs_k = recent_obs_k

    def is_due(
        self,
        *,
        tokens_since_memo: int,
        elapsed_s: float,
        drift_triggered: bool = False,
    ) -> bool:
        return (
            drift_triggered
            or tokens_since_memo >= self.consolidate_tokens
            or elapsed_s >= self.consolidate_minutes * 60.0
        )

    def soft_reset(
        self,
        *,
        worker: Any,
        assembler: StreamAssembler,
        goal: str,
        latest_memo_text: str,
        recent_obs_texts: Sequence[str] = (),
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> Any:
        """Rebuild fresh state from preamble + latest <memo> + recent K observation summaries."""
        state = worker.initial_state()

        preamble = assembler.render_preamble(goal=goal, system_prompt=system_prompt)
        state = worker.prefill(state, preamble.token_ids).state

        if latest_memo_text.strip():
            memo_ids = assembler.tokenizer.encode(latest_memo_text.strip() + "\n")
            state = worker.prefill(state, memo_ids).state

        tail = list(recent_obs_texts)[-self.recent_obs_k :]
        for idx, text in enumerate(tail, start=1):
            obs_seg = assembler.render_input(
                InputEvent(src="recent_obs", event_id=idx, pri=0, text=text)
            )
            state = worker.prefill(state, obs_seg.token_ids, content_span=obs_seg.content_span).state

        return state
