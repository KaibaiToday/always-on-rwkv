"""Benchmark report generator (Markdown/JSON) and O4 online-learning decision gate (§10.4 & O4)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

from always_on.eval.bench import TrackResult


@dataclass(frozen=True)
class O4Decision:
    """Decision gate determining whether L1/L2 suffices or L3 nightly LoRA is needed."""

    proceed_to_l3: bool
    memory_score: float
    threshold: float
    reason: str


def evaluate_o4_decision(
    results: Sequence[TrackResult],
    *,
    threshold: float = 0.85,
) -> O4Decision:
    """Check Track D memory probes against the 85% O4 threshold (ONLINE_LEARNING.md §7)."""
    d_scores = [
        r.score
        for r in results
        if "Track D" in r.track and "Poisoning" not in r.track
    ]
    if not d_scores:
        return O4Decision(
            proceed_to_l3=False,
            memory_score=0.0,
            threshold=threshold,
            reason="No Track D memory probes found; defer L3 until probes run.",
        )

    avg = sum(d_scores) / len(d_scores)
    if avg >= threshold:
        return O4Decision(
            proceed_to_l3=False,
            memory_score=avg,
            threshold=threshold,
            reason=f"L1/L2 memory score {avg:.1%} >= {threshold:.0%}; stay on L1/L2 and defer L3.",
        )
    return O4Decision(
        proceed_to_l3=True,
        memory_score=avg,
        threshold=threshold,
        reason=f"L1/L2 memory score {avg:.1%} < {threshold:.0%}; unlock O5 L3 nightly LoRA.",
    )


def render_markdown_report(
    results: Sequence[TrackResult],
    *,
    baseline: Sequence[TrackResult] | None = None,
    title: str = "mini-ReactiveBench Evaluation Report",
    o4_threshold: float = 0.85,
) -> str:
    """Render Markdown comparison table + O4 decision summary."""
    base_map = {r.track: r.score for r in baseline} if baseline else {}
    lines = [
        f"# {title}",
        "",
        "| Track | Status | Score | Delta vs Baseline | Details |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        if r.track in base_map:
            delta = r.score - base_map[r.track]
            delta_str = f"{delta:+.2%}"
        else:
            delta_str = "—"
        details_str = json.dumps(r.details, ensure_ascii=False)
        lines.append(
            f"| {r.track} | {status} | {r.score:.2%} | {delta_str} | `{details_str}` |"
        )

    o4 = evaluate_o4_decision(results, threshold=o4_threshold)
    lines.extend(
        [
            "",
            "## O4 Online Learning Decision Gate",
            f"- **Memory Layer Score**: `{o4.memory_score:.2%}` (threshold `{o4.threshold:.0%}`)",
            f"- **Proceed to L3 (O5)**: `{o4.proceed_to_l3}`",
            f"- **Rationale**: {o4.reason}",
        ]
    )
    return "\n".join(lines) + "\n"


def export_report(
    results: Sequence[TrackResult],
    *,
    md_out: str | Path,
    json_out: str | Path | None = None,
    baseline: Sequence[TrackResult] | None = None,
) -> O4Decision:
    """Write Markdown (and optional JSON) evaluation report to disk."""
    md_path = Path(md_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_text = render_markdown_report(results, baseline=baseline)
    md_path.write_text(md_text, encoding="utf-8")

    o4 = evaluate_o4_decision(results)
    if json_out is not None:
        j_path = Path(json_out)
        j_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tracks": [asdict(r) for r in results],
            "o4_decision": asdict(o4),
        }
        j_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return o4
