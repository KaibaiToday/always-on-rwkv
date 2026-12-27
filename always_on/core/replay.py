"""Deterministic stream log loader and counterfactual fork utility (§9.1 & §6.4).

Pure Python, zero imports from always_on.runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

from always_on.core.state import StateManager, StateSnapshot


@dataclass(frozen=True)
class CounterfactualDiff:
    """Comparison of two counterfactual branches forked from the same snapshot."""

    branch_a_outputs: tuple[int, ...]
    branch_b_outputs: tuple[int, ...]
    first_divergent_step: int | None
    diverged: bool


def load_stream_events(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Load audited stream events from a JSONL file."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Stream log not found: {path}")
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


def run_counterfactual_fork(
    *,
    worker_a: Any,
    worker_b: Any,
    state_mgr: StateManager,
    base_snapshot: StateSnapshot,
    branch_a_chunks: Sequence[Sequence[int]],
    branch_b_chunks: Sequence[Sequence[int]],
    steps: int = 16,
    sampling: Any | None = None,
) -> CounterfactualDiff:
    """Fork `base_snapshot` into two isolated branches, inject different chunks, and diff."""
    snap_a = state_mgr.fork(base_snapshot)
    snap_b = state_mgr.fork(base_snapshot)

    state_a = worker_a.restore(snap_a)
    state_b = worker_b.restore(snap_b)

    for chunk in branch_a_chunks:
        if chunk:
            state_a = worker_a.prefill(state_a, chunk).state
    for chunk in branch_b_chunks:
        if chunk:
            state_b = worker_b.prefill(state_b, chunk).state

    out_a: list[int] = []
    out_b: list[int] = []
    for _ in range(steps):
        res_a = worker_a.step(state_a, sampling)
        res_b = worker_b.step(state_b, sampling)
        state_a = res_a.state
        state_b = res_b.state
        out_a.append(int(res_a.token_id))
        out_b.append(int(res_b.token_id))

    first_div: int | None = None
    for idx, (ta, tb) in enumerate(zip(out_a, out_b)):
        if ta != tb:
            first_div = idx
            break

    return CounterfactualDiff(
        branch_a_outputs=tuple(out_a),
        branch_b_outputs=tuple(out_b),
        first_divergent_step=first_div,
        diverged=first_div is not None,
    )
