"""L3 nightly LoRA consolidation pipeline with interleaved replay & regression veto (ONLINE_LEARNING.md §3 & §6)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class L3ConsolidationConfig:
    """Guardrail parameters for nightly LoRA consolidation."""

    replay_old_ratio: int = 4          # 1:4 new:old interleaved replay
    max_candidates_per_run: int = 200
    lora_rank: int = 16
    learning_rate: float = 1e-5
    max_regression_drop: float = 0.01  # Veto if any probe drops > 1%


@dataclass(frozen=True)
class RegressionReport:
    """Before/after comparison on general, protocol, and persona probes."""

    general_before: float
    general_after: float
    protocol_before: float
    protocol_after: float
    persona_before: float
    persona_after: float
    passed: bool
    veto_reason: str | None = None


@dataclass(frozen=True)
class ConsolidationPlan:
    """Versioned consolidation artifact ready for cloud A100 execution."""

    accepted: bool
    adapter_version: str
    new_sample_count: int
    old_replay_count: int
    interleaved_ids: tuple[str, ...]
    replay_from_checkpoint: str
    regression: RegressionReport


class L3ConsolidationPipeline:
    """Builds interleaved replay sets and enforces regression veto before adapter switch."""

    def __init__(self, config: L3ConsolidationConfig | None = None) -> None:
        self.config = config if config is not None else L3ConsolidationConfig()

    def load_candidates(self, candidates_path: str | Path) -> list[dict[str, Any]]:
        path = Path(candidates_path)
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") in ("correction", "repeat"):
                rows.append(row)
        return rows[: self.config.max_candidates_per_run]

    def build_interleaved_ids(
        self,
        new_ids: Sequence[str],
        old_ids: Sequence[str],
    ) -> list[str]:
        """Interleave 1 new sample with `replay_old_ratio` old samples to prevent forgetting."""
        if not new_ids:
            return []
        if not old_ids:
            return list(new_ids)

        interleaved: list[str] = []
        old_idx = 0
        n_old = len(old_ids)
        for nid in new_ids:
            interleaved.append(nid)
            for _ in range(self.config.replay_old_ratio):
                interleaved.append(old_ids[old_idx % n_old])
                old_idx += 1
        return interleaved

    def evaluate_regression_veto(
        self,
        *,
        general_before: float,
        general_after: float,
        protocol_before: float,
        protocol_after: float,
        persona_before: float,
        persona_after: float,
    ) -> RegressionReport:
        tol = self.config.max_regression_drop
        reasons: list[str] = []
        if (general_before - general_after) > tol:
            reasons.append("general_drop")
        if (protocol_before - protocol_after) > tol:
            reasons.append("protocol_drop")
        if (persona_before - persona_after) > tol:
            reasons.append("persona_drop")

        passed = len(reasons) == 0
        return RegressionReport(
            general_before=general_before,
            general_after=general_after,
            protocol_before=protocol_before,
            protocol_after=protocol_after,
            persona_before=persona_before,
            persona_after=persona_after,
            passed=passed,
            veto_reason=None if passed else ",".join(reasons),
        )

    def prepare_switch_manifest(
        self,
        *,
        candidates_path: str | Path,
        old_sample_ids: Sequence[str],
        adapter_version: str,
        replay_from_checkpoint: str,
        regression_scores: dict[str, float],
    ) -> ConsolidationPlan:
        """Assemble replay plan and apply regression veto gate."""
        candidates = self.load_candidates(candidates_path)
        new_ids = [f"cand_{i}" for i in range(len(candidates))]
        interleaved = self.build_interleaved_ids(new_ids, old_sample_ids)

        reg = self.evaluate_regression_veto(
            general_before=regression_scores["general_before"],
            general_after=regression_scores["general_after"],
            protocol_before=regression_scores["protocol_before"],
            protocol_after=regression_scores["protocol_after"],
            persona_before=regression_scores["persona_before"],
            persona_after=regression_scores["persona_after"],
        )
        return ConsolidationPlan(
            accepted=reg.passed and len(new_ids) > 0,
            adapter_version=adapter_version,
            new_sample_count=len(new_ids),
            old_replay_count=max(0, len(interleaved) - len(new_ids)),
            interleaved_ids=tuple(interleaved),
            replay_from_checkpoint=replay_from_checkpoint,
            regression=reg,
        )
