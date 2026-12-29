"""Executive scheduling loop: token-boundary preemption, rhythms, and L1/L2 hooks (§5)."""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from always_on.core.assembler import StreamAssembler
from always_on.core.protocol import (
    DEFAULT_SYSTEM_PROMPT,
    EnvEvent,
    InputEvent,
    ToolResultEvent,
)
from always_on.core.state import StateManager, StateSnapshot, replay_from_log
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityLevel, ImmunityMonitor
from always_on.runtime.bus import InputBus, ObsPriority, QueuedObservation
from always_on.runtime.parser import StreamParser
from always_on.runtime.worker import ModelWorker, SamplingConfig

if TYPE_CHECKING:
    from always_on.perception.adapters import EnvAggregator


def _format_wall_clock(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.strftime("%H:%M:%S")


class Executive:
    """Orchestrator main loop coordinating perception, cognition, expression, memory, and immunity."""

    def __init__(
        self,
        *,
        worker: ModelWorker,
        assembler: StreamAssembler,
        state_mgr: StateManager,
        parser: StreamParser,
        bus: InputBus,
        env_agg: EnvAggregator,
        outbox: Outbox,
        monitor: ImmunityMonitor,
        ladder: ImmunityLadder,
        sampling: SamplingConfig | None = None,
        env_period_s: float = 1.0,
        snapshot_period_s: float = 1.0,
        max_tool_tokens: int = 512,
        think_hz: float = 12.0,
        think_hz_idle: float = 3.0,
        idle_threshold_s: float = 10.0,
        # Optional Phase 2 hooks
        surprise_gate: Any | None = None,
        memory_log: Any | None = None,
        recall_engine: Any | None = None,
        value_gate: Any | None = None,
        memo_store: Any | None = None,
        consolidator: Any | None = None,
        stream_log_path: str | Path | None = None,
        telemetry_logger: Any | None = None,
        budget_controller: Any | None = None,
        allow_abort_injection: bool = True,
    ) -> None:
        self.worker = worker
        self.assembler = assembler
        self.state_mgr = state_mgr
        self.parser = parser
        self.bus = bus
        self.env_agg = env_agg
        self.outbox = outbox
        self.monitor = monitor
        self.ladder = ladder
        self.sampling = sampling if sampling is not None else SamplingConfig()

        self.env_period_s = env_period_s
        self.snapshot_period_s = snapshot_period_s
        self.max_tool_tokens = max_tool_tokens
        self.think_hz = think_hz
        self.think_hz_idle = think_hz_idle
        self.idle_threshold_s = idle_threshold_s

        self.surprise_gate = surprise_gate
        self.memory_log = memory_log
        self.recall_engine = recall_engine
        self.value_gate = value_gate
        self.memo_store = memo_store
        self.consolidator = consolidator
        self.stream_log_path = Path(stream_log_path) if stream_log_path is not None else None
        self.telemetry_logger = telemetry_logger
        self.budget_controller = budget_controller
        self.allow_abort_injection = bool(allow_abort_injection)

        self.state: Any = worker.initial_state()
        self.goal: str = ""
        self.system_prompt: str = DEFAULT_SYSTEM_PROMPT
        self.booted: bool = False
        self.last_snapshot_ts: float = 0.0
        self.last_consolidation_ts: float = 0.0
        self._last_telemetry_ts: float = 0.0
        self._current_ts: float = 0.0
        self._memo_due_notified: bool = False
        self.consolidation_count: int = 0
        self.injected_obs_count: int = 0
        self._tool_event_seq: int = 0
        self._token_log: list[list[int]] = []
        self._recent_obs_texts: list[str] = []
        self._obs_history: deque[tuple[float, Any, bool]] = deque(maxlen=128)
        self.recall_queries: list[str] = []
        self.recall_hits: list[int] = []

    def _log_stream_event(self, kind: str, data: dict[str, Any]) -> None:
        if self.stream_log_path is None:
            return
        self.stream_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.stream_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, **data}, ensure_ascii=False) + "\n")

    def _prefill_segment(self, token_ids: tuple[int, ...] | list[int], content_span: tuple[int, int] | None = None) -> float | None:
        if not token_ids:
            return None
        res = self.worker.prefill(self.state, token_ids, content_span=content_span)
        self.state = res.state
        self._token_log.append(list(token_ids))
        if self.budget_controller is not None:
            self.budget_controller.record_injected(len(token_ids), self._current_ts)
        return res.nll_mean

    def boot(
        self,
        goal: str,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        now: float = 0.0,
    ) -> None:
        """Prefill preamble (+ latest memo if available), initial <env>, and open <think>."""
        self._current_ts = now
        self.goal = goal
        self.system_prompt = system_prompt
        self.state = self.worker.initial_state()
        self._token_log.clear()

        preamble = self.assembler.render_preamble(goal=goal, system_prompt=system_prompt)
        self._prefill_segment(preamble.token_ids)

        if self.memo_store is not None and getattr(self.memo_store, "latest_raw", None):
            memo_ids = self.assembler.tokenizer.encode(self.memo_store.latest_raw + "\n")
            self._prefill_segment(memo_ids)

        env_seg = self.assembler.render_env(self.env_agg.render(now, _format_wall_clock(now)))
        self._prefill_segment(env_seg.token_ids)

        open_think = self.assembler.open_think()
        self._prefill_segment(open_think.token_ids)
        self.parser.on_orchestrator_open_think()

        self.last_snapshot_ts = now
        self.last_consolidation_ts = now
        self.booted = True

    def env_due(self, now: float) -> bool:
        return (now - self.env_agg.last_env_ts) >= self.env_period_s

    def current_think_hz(self, now: float) -> float:
        idle = now - self.env_agg.last_input_ts
        base_hz = self.think_hz_idle if idle >= self.idle_threshold_s else self.think_hz
        if self.budget_controller is not None:
            b_status = self.budget_controller.status(now)
            if b_status.gen_budget_low:
                return min(base_hz, b_status.recommended_think_hz)
        return base_hz

    def _inject_env(self, now: float, *, note: str | None = None, budget: str | None = None) -> None:
        coalesced = self.bus.drain_coalesced_changes()
        if coalesced:
            self.env_agg.add_changes(coalesced)
        if note is not None:
            self.env_agg.set_note(note)
        if budget is not None:
            self.env_agg.set_budget(budget)

        was_in_think = self.parser.in_think()
        if was_in_think:
            self._prefill_segment(self.assembler.close_think().token_ids)
            self.parser.on_orchestrator_close_think()

        env_ev: EnvEvent = self.env_agg.render(now, _format_wall_clock(now))
        env_seg = self.assembler.render_env(env_ev)
        self._prefill_segment(env_seg.token_ids)
        self._log_stream_event("env", {"t": now, "text": env_seg.text.strip()})

        self._prefill_segment(self.assembler.open_think().token_ids)
        self.parser.on_orchestrator_open_think()

    def _interrupt_and_inject(self, obs: QueuedObservation, now: float) -> None:
        if self.parser.in_think():
            self._prefill_segment(self.assembler.close_think().token_ids)
            self.parser.on_orchestrator_close_think()

        # Optional L1 Recall before user/sensor input (§3.4 & §7.3)
        if obs.needs_recall and self.recall_engine is not None and isinstance(obs.event, InputEvent):
            memo_hint = ""
            if self.memo_store is not None and getattr(self.memo_store, "latest", None):
                latest = self.memo_store.latest
                memo_hint = f"{latest.get('待办', '')} {latest.get('用户', '')}".strip()
            query = f"{obs.event.text} {memo_hint}".strip()
            items = self.recall_engine.retrieve(query, now=now)
            self.recall_queries.append(query)
            self.recall_hits.append(len(items))
            self.monitor.observe_recall(len(items) > 0)
            if items:
                recall_seg = self.assembler.render_recall(query=obs.event.text, items=items)
                if recall_seg is not None:
                    self._prefill_segment(recall_seg.token_ids)
                    self._log_stream_event("recall", {"t": now, "ids": [i.entry_id for i in items]})

        # Render and inject the observation itself
        if isinstance(obs.event, InputEvent):
            self._obs_history.append((now, obs.event, obs.needs_recall))
            seg = self.assembler.render_input(obs.event)
            nll = self._prefill_segment(seg.token_ids, content_span=seg.content_span)
            self.env_agg.on_external_input(now)
            self.injected_obs_count += 1
            self._recent_obs_texts.append(obs.event.text)
            self._recent_obs_texts = self._recent_obs_texts[-16:]
            self._log_stream_event("input", {"t": now, "src": obs.src, "text": obs.event.text})

            gate_decision = None
            if self.value_gate is not None and obs.src == "user":
                gate_decision = self.value_gate.evaluate(obs.event.text, now=now)

            if self.surprise_gate is not None and nll is not None:
                is_corr = gate_decision is not None and gate_decision.event == "correction"
                s_res = self.surprise_gate.observe(nll, is_correction=is_corr)
                self.monitor.observe_surprise(s_res.z_score)
                if s_res.should_write and self.memory_log is not None:
                    ev_tag = gate_decision.event if gate_decision is not None else "none"
                    self.memory_log.append(
                        timestamp=_format_wall_clock(now),
                        kind="input",
                        speaker=obs.src,
                        text=obs.event.text,
                        surprise=s_res.nll,
                        z_score=s_res.z_score,
                        event=ev_tag,
                        importance=s_res.importance,
                    )

        elif isinstance(obs.event, ToolResultEvent):
            self._obs_history.append((now, obs.event, False))
            seg = self.assembler.render_tool_result(obs.event)
            self._prefill_segment(seg.token_ids)
            self.injected_obs_count += 1
            self._log_stream_event("tool_result", {"t": now, "status": obs.event.status})

        self._prefill_segment(self.assembler.open_think().token_ids)
        self.parser.on_orchestrator_open_think()

    def _handle_immunity(self, level: ImmunityLevel, now: float) -> str | None:
        if level == ImmunityLevel.OK:
            return None
        metrics = self.monitor.metrics(now)
        res = self.ladder.intervene(level, metrics, self.sampling, self.state_mgr, now)
        if res.action == "inject_env_note" and res.env_note:
            self._inject_env(now, note=res.env_note)
        elif res.action == "rollback_snapshot" and res.rollback_snapshot is not None:
            snap = res.rollback_snapshot
            self.state = replay_from_log(self.worker, [], base_snapshot=snap)
            self.parser.reset_segment()
            self.monitor.clear_after_reset()
            # Replay external observations that arrived after the snapshot (§9.3 & §7.3)
            for ts, ev, needs_rec in list(self._obs_history):
                if ts <= snap.wall_clock:
                    continue
                if isinstance(ev, InputEvent):
                    if needs_rec and self.recall_engine is not None:
                        hits = self.recall_engine.retrieve(ev.text, now=now)
                        self.recall_hits.append(len(hits))
                        self.monitor.observe_recall(len(hits) > 0)
                        if hits:
                            r_seg = self.assembler.render_recall(query=ev.text, items=hits)
                            if r_seg is not None:
                                self._prefill_segment(r_seg.token_ids)
                    seg = self.assembler.render_input(ev)
                    self._prefill_segment(seg.token_ids, content_span=seg.content_span)
                elif isinstance(ev, ToolResultEvent):
                    seg = self.assembler.render_tool_result(ev)
                    self._prefill_segment(seg.token_ids)
            self._prefill_segment(self.assembler.open_think().token_ids)
            self.parser.on_orchestrator_open_think()
        elif res.action in ("soft_reset", "hard_restart"):
            self._soft_or_hard_reset(now)
        return res.action

    def _soft_or_hard_reset(self, now: float) -> None:
        latest_memo = getattr(self.memo_store, "latest_raw", None) if self.memo_store is not None else None
        if self.consolidator is not None and latest_memo:
            self.state = self.consolidator.soft_reset(
                worker=self.worker,
                assembler=self.assembler,
                goal=self.goal,
                latest_memo_text=latest_memo,
                recent_obs_texts=self._recent_obs_texts,
                system_prompt=self.system_prompt,
            )
        else:
            self.boot(goal=self.goal, system_prompt=self.system_prompt, now=now)
        self.parser.reset_segment()
        self.monitor.clear_after_reset()
        self._prefill_segment(self.assembler.open_think().token_ids)
        self.parser.on_orchestrator_open_think()

    def tick_once(self, now: float) -> dict[str, Any]:
        """Execute one deterministic scheduling + generation step at timestamp `now`."""
        if not self.booted:
            raise RuntimeError("Executive.boot() must be called before tick_once()")

        self._current_ts = now
        preempted = False
        aborted = False
        delivered: list[str] = []
        immunity_action: str | None = None

        # 1. Abort overlong atomic segment (<tool> / <memo>) only when enabled
        if (
            self.allow_abort_injection
            and self.parser.in_atomic_segment()
            and self.parser.segment_token_count() >= self.max_tool_tokens
        ):
            self._prefill_segment(self.assembler.render_abort().token_ids)
            self.parser.on_abort()
            aborted = True
        # 2. Preempt or inject periodic <env> only outside atomic segments (I2)
        elif not self.parser.in_atomic_segment():
            obs = self.bus.pop_ready(now)
            if obs is not None:
                self._interrupt_and_inject(obs, now)
                preempted = True
            elif self.env_due(now):
                self._inject_env(now)
            elif (
                self.consolidator is not None
                and not self._memo_due_notified
                and self.consolidator.is_due(
                    tokens_since_memo=self.env_agg.tokens_since_memo,
                    elapsed_s=now - self.last_consolidation_ts,
                )
            ):
                self._inject_env(now, budget="memo_due")
                self._memo_due_notified = True

        # 3. Step model by 1 token
        step_res = self.worker.step(self.state, self.sampling)
        self.state = step_res.state
        self._token_log.append([step_res.token_id])
        self.parser.push(step_res.token_id)
        self.env_agg.on_tokens_generated(1)
        if self.budget_controller is not None:
            self.budget_controller.record_generated(1, now)
            b_status = self.budget_controller.status(now)
            if b_status.gen_budget_low:
                self.env_agg.set_budget("low")

        seg_len = self.parser.segment_token_count() if self.parser.in_think() else 0
        tool_len = self.parser.segment_token_count() if self.parser.in_atomic_segment() else 0
        self.monitor.observe_token(step_res.token_id, seg_len=seg_len, tool_len=tool_len)

        # 4. Drain any closed/empty/aborted <tool> events
        for ev in self.parser.take_tool_events():
            self._tool_event_seq += 1
            eid = self._tool_event_seq
            if ev.status == "ok":
                tr = self.outbox.send(ev.text, now=now, event_id=eid)
                self.monitor.observe_output(ev.text, now=now)
                if tr.status == "delivered":
                    delivered.append(ev.text)
                self.bus.push(tr, priority=ObsPriority.TOOL_RESULT, src="outbox", timestamp=now)
            elif ev.status == "empty":
                tr = ToolResultEvent(status="empty", event_id=eid)
                self.bus.push(tr, priority=ObsPriority.TOOL_RESULT, src="outbox", timestamp=now)
            elif ev.status == "aborted":
                tr = ToolResultEvent(status="aborted", event_id=eid)
                self.bus.push(tr, priority=ObsPriority.TOOL_RESULT, src="outbox", timestamp=now)

        # 5. Store any closed <memo>
        while self.parser.memo_closed():
            raw_memo = self.parser.take_memo()
            if raw_memo is not None:
                if self.memo_store is not None:
                    self.memo_store.store_raw(raw_memo)
                self.env_agg.on_memo_saved()
                self.env_agg.set_budget(None)
                self._memo_due_notified = False
                self.last_consolidation_ts = now
                self.consolidation_count += 1
                if self.worker.capabilities.supports_state_snapshot:
                    snap = self.worker.snapshot(self.state)
                    snap.wall_clock = now
                    snap.injected_obs_count = self.injected_obs_count
                    self.state_mgr.save_checkpoint(f"memo_{self.consolidation_count}", snap)

        # 6. Immunity check & intervention
        lvl = self.monitor.level(now)
        if lvl != ImmunityLevel.OK:
            immunity_action = self._handle_immunity(lvl, now)

        if self.telemetry_logger is not None and (
            lvl != ImmunityLevel.OK or (now - self._last_telemetry_ts) >= 5.0
        ):
            self.telemetry_logger.record(
                now=now,
                metrics=self.monitor.metrics(now),
                level=lvl,
                action=immunity_action,
            )
            self._last_telemetry_ts = now

        # 7. Ring snapshot
        if self.worker.capabilities.supports_state_snapshot and (now - self.last_snapshot_ts) >= self.snapshot_period_s:
            snap = self.worker.snapshot(self.state)
            snap.wall_clock = now
            snap.injected_obs_count = self.injected_obs_count
            self.state_mgr.push_ring(snap)
            self.last_snapshot_ts = now

        return {
            "token_id": step_res.token_id,
            "preempted": preempted,
            "aborted": aborted,
            "delivered": delivered,
            "immunity_action": immunity_action,
            "think_hz": self.current_think_hz(now),
        }

    async def run(
        self,
        max_steps: int,
        clock_fn: Callable[[int], float] | None = None,
    ) -> None:
        """Run up to `max_steps` iterations asynchronously."""
        for i in range(max_steps):
            now = clock_fn(i) if clock_fn is not None else (i * 0.1)
            self.tick_once(now)
            await asyncio.sleep(0)
