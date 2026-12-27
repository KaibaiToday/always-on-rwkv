"""Offline 'sleep' replay: idle episodic consolidation without external output (§7.6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from always_on.core.assembler import StreamAssembler
from always_on.core.protocol import DEFAULT_SYSTEM_PROMPT, EnvEvent, InputEvent
from always_on.memory.log import EpisodicLog
from always_on.memory.memo import MemoStore
from always_on.runtime.parser import StreamParser
from always_on.runtime.worker import ModelWorker, SamplingConfig


@dataclass
class SleepReport:
    """Result of an offline sleep-replay consolidation cycle."""

    replayed_episodes: int
    memo_updated: bool
    parsed_memo: dict[str, str]
    new_state: Any


class SleepReplayer:
    """Replays recent episodic memories into a fresh state during idle periods."""

    def __init__(
        self,
        *,
        idle_sleep_s: float = 300.0,
        max_episodes: int = 16,
        max_gen_tokens: int = 256,
    ) -> None:
        self.idle_sleep_s = idle_sleep_s
        self.max_episodes = max_episodes
        self.max_gen_tokens = max_gen_tokens

    def is_sleep_due(self, idle_s: float) -> bool:
        return idle_s >= self.idle_sleep_s

    def run_sleep_replay(
        self,
        *,
        worker: ModelWorker,
        assembler: StreamAssembler,
        goal: str,
        memory_log: EpisodicLog,
        memo_store: MemoStore,
        sampling: SamplingConfig | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> SleepReport:
        """Replay recent episodes into a fresh state and consolidate into <memo>.

        Never emits any external <tool> output.
        """
        samp = sampling if sampling is not None else SamplingConfig()
        state = worker.initial_state()
        preamble = assembler.render_preamble(goal=goal, system_prompt=system_prompt)
        state = worker.prefill(state, preamble.token_ids).state

        episodes = memory_log.recent(self.max_episodes)
        for ep in episodes:
            seg = assembler.render_input(
                InputEvent(src=ep.speaker, event_id=ep.entry_id, pri=0, text=ep.text)
            )
            state = worker.prefill(state, seg.token_ids, content_span=seg.content_span).state

        env_due = assembler.render_env(EnvEvent(budget="memo_due", note="sleep_replay"))
        state = worker.prefill(state, env_due.token_ids).state
        state = worker.prefill(state, assembler.open_think().token_ids).state

        parser = StreamParser(tokenizer=assembler.tokenizer)
        parser.on_orchestrator_open_think()

        memo_updated = False
        parsed_memo = dict(memo_store.latest)
        for _ in range(self.max_gen_tokens):
            res = worker.step(state, samp)
            state = res.state
            parser.push(res.token_id)
            # Discard any accidental tool events; sleep replay never speaks externally
            if parser.has_tool_events():
                parser.take_tool_events()
            if parser.memo_closed():
                raw_memo = parser.take_memo()
                if raw_memo is not None:
                    parsed_memo = memo_store.store_raw(raw_memo)
                    memo_updated = True
                break

        return SleepReport(
            replayed_episodes=len(episodes),
            memo_updated=memo_updated,
            parsed_memo=parsed_memo,
            new_state=state,
        )
