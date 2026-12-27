"""Interactive async session controller with operator slash-commands."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from typing import Any

from always_on.app import RuntimeBundle
from always_on.memory.sleep import SleepReplayer


@dataclass(frozen=True)
class CommandResponse:
    """Structured response for operator slash-commands (/status, /memo, /recall, /sleep, /quit)."""

    is_command: bool
    command: str
    output: str
    should_quit: bool = False


class InteractiveSession:
    """Coordinates async Executive ticks with user messages and operator commands."""

    def __init__(
        self,
        bundle: RuntimeBundle,
        *,
        sleep_replayer: SleepReplayer | None = None,
    ) -> None:
        self.bundle = bundle
        self.sleep_replayer = sleep_replayer if sleep_replayer is not None else SleepReplayer()
        self.now: float = 0.0
        self.stopped: bool = False

    def boot(self, goal: str, now: float = 0.0) -> None:
        self.now = now
        self.bundle.executive.boot(goal=goal, now=now)

    def submit_user_text(self, text: str, *, now: float | None = None) -> CommandResponse:
        """Handle operator slash-commands or push normal user text onto InputBus."""
        ts = self.now if now is None else now
        stripped = text.strip()
        if not stripped.startswith("/"):
            self.bundle.text_adapter.push_text(text, now=ts)
            return CommandResponse(is_command=False, command="", output="")

        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/quit":
            self.stopped = True
            return CommandResponse(is_command=True, command="/quit", output="Session stopped.", should_quit=True)

        if cmd == "/status":
            m = self.bundle.executive.monitor.metrics(ts)
            payload: dict[str, Any] = {
                "step": getattr(self.bundle.executive.state, "step", 0),
                "parser_state": self.bundle.executive.parser.state.value,
                "bus_size": self.bundle.executive.bus.size,
                "ring_snapshots": self.bundle.executive.state_mgr.ring_size_current,
                "episodes": len(self.bundle.memory_log.all_entries()),
                "rep4": round(m.rep4, 4),
                "novelty": round(m.novelty, 4),
                "think_leak": round(m.think_leak, 4),
            }
            return CommandResponse(
                is_command=True,
                command="/status",
                output=json.dumps(payload, ensure_ascii=False),
            )

        if cmd == "/memo":
            return CommandResponse(
                is_command=True,
                command="/memo",
                output=json.dumps(self.bundle.memo_store.latest, ensure_ascii=False),
            )

        if cmd == "/recall":
            eng = self.bundle.executive.recall_engine
            if eng is None:
                return CommandResponse(is_command=True, command="/recall", output="[]")
            hits = eng.retrieve(arg or " ", now=ts)
            return CommandResponse(
                is_command=True,
                command="/recall",
                output=json.dumps([h.render_line() for h in hits], ensure_ascii=False),
            )

        if cmd == "/sleep":
            rep = self.sleep_replayer.run_sleep_replay(
                worker=self.bundle.executive.worker,
                assembler=self.bundle.executive.assembler,
                goal=self.bundle.executive.goal,
                memory_log=self.bundle.memory_log,
                memo_store=self.bundle.memo_store,
                sampling=self.bundle.executive.sampling,
                system_prompt=self.bundle.executive.system_prompt,
            )
            self.bundle.executive.state = rep.new_state
            self.bundle.executive.parser.reset_segment()
            self.bundle.executive.parser.on_orchestrator_open_think()
            return CommandResponse(
                is_command=True,
                command="/sleep",
                output=json.dumps(
                    {"replayed": rep.replayed_episodes, "memo_updated": rep.memo_updated},
                    ensure_ascii=False,
                ),
            )

        return CommandResponse(
            is_command=True,
            command=cmd,
            output=f"Unknown command: {cmd}",
        )

    async def step_loop(
        self,
        *,
        max_steps: int,
        dt_s: float = 0.25,
    ) -> list[str]:
        """Run up to `max_steps` async ticks unless stopped by /quit."""
        delivered: list[str] = []
        for _ in range(max_steps):
            if self.stopped:
                break
            self.now = round(self.now + dt_s, 6)
            info = self.bundle.executive.tick_once(self.now)
            delivered.extend(info["delivered"])
            await asyncio.sleep(0)
        return delivered
