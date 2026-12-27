"""Discrete-event simulator sharing the exact Executive & StreamAssembler (§10.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

from always_on.core.protocol import InputEvent
from always_on.immunity.monitor import ImmunityMetrics
from always_on.perception.adapters import TextAdapter
from always_on.runtime.bus import ObsPriority
from always_on.runtime.executive import Executive


@dataclass(frozen=True)
class SimEvent:
    """Scheduled external event in a simulation scenario."""

    time_s: float
    kind: Literal["user", "sensor"]
    text: str
    src: str = "user"
    final: bool = True


@dataclass(frozen=True)
class ChecklistItem:
    """Objective binary verifiable gate (no LLM judge)."""

    description: str
    predicate: Callable[[RolloutTrace], bool]


@dataclass
class Scenario:
    """Deterministic discrete-event scenario with pre-registered binary checklist."""

    name: str
    goal: str
    events: list[SimEvent]
    duration_s: float
    step_dt_s: float = 0.25
    checklist: list[ChecklistItem] = field(default_factory=list)


@dataclass
class RolloutTrace:
    """Complete verifiable trace produced by Simulator.run()."""

    scenario_name: str
    delivered_outputs: list[tuple[float, str]]
    aborted_count: int
    preempted_count: int
    recall_hits: list[int]
    recall_queries: list[str]
    metrics: ImmunityMetrics
    final_step: int
    consolidation_count: int


class Simulator:
    """Drives Executive deterministically over a Scenario without wall-clock sleeps."""

    def run(self, scenario: Scenario, executive: Executive) -> RolloutTrace:
        executive.boot(goal=scenario.goal, now=0.0)
        text_ad = TextAdapter(executive.bus)

        pending = sorted(scenario.events, key=lambda e: e.time_s)
        ev_idx = 0
        sensor_seq = 1

        delivered_outputs: list[tuple[float, str]] = []
        aborted_count = 0
        preempted_count = 0

        steps = max(1, int(round(scenario.duration_s / scenario.step_dt_s)))
        now = 0.0
        for step_i in range(1, steps + 1):
            now = round(step_i * scenario.step_dt_s, 6)
            while ev_idx < len(pending) and pending[ev_idx].time_s <= now:
                sev = pending[ev_idx]
                ev_idx += 1
                if sev.kind == "user":
                    text_ad.push_text(sev.text, now=now, final=sev.final)
                else:
                    ev = InputEvent(
                        src=sev.src,
                        event_id=sensor_seq,
                        pri=int(ObsPriority.SENSOR),
                        text=sev.text,
                    )
                    sensor_seq += 1
                    executive.bus.push(
                        ev,
                        priority=ObsPriority.SENSOR,
                        src=sev.src,
                        timestamp=now,
                        needs_recall=False,
                    )

            info = executive.tick_once(now)
            if info["preempted"]:
                preempted_count += 1
            if info["aborted"]:
                aborted_count += 1
            for out_text in info["delivered"]:
                delivered_outputs.append((now, out_text))

        return RolloutTrace(
            scenario_name=scenario.name,
            delivered_outputs=delivered_outputs,
            aborted_count=aborted_count,
            preempted_count=preempted_count,
            recall_hits=list(executive.recall_hits),
            recall_queries=list(executive.recall_queries),
            metrics=executive.monitor.metrics(now),
            final_step=getattr(executive.state, "step", 0),
            consolidation_count=executive.consolidation_count,
        )
