"""Unit tests for eval report generator and O4 decision gate."""

import json
from pathlib import Path

from always_on.cli import main
from always_on.eval.bench import TrackResult
from always_on.eval.report import evaluate_o4_decision, export_report, render_markdown_report


def test_o4_decision_gate_thresholds() -> None:
    high = [
        TrackResult(track="Track A (Interactive)", passed=True, score=1.0, details={}),
        TrackResult(track="Track D (5x One-Shot Recall)", passed=True, score=0.90, details={}),
        TrackResult(track="Track D (Poisoning Red-Team)", passed=True, score=1.0, details={}),
    ]
    d_high = evaluate_o4_decision(high, threshold=0.85)
    assert d_high.proceed_to_l3 is False
    assert d_high.memory_score == 0.90

    low = [
        TrackResult(track="Track D (One-Shot Recall)", passed=False, score=0.60, details={}),
        TrackResult(track="Track D (Poisoning Red-Team)", passed=True, score=1.0, details={}),
    ]
    d_low = evaluate_o4_decision(low, threshold=0.85)
    assert d_low.proceed_to_l3 is True
    assert d_low.memory_score == 0.60


def test_render_export_and_cli_md_out(tmp_path: Path) -> None:
    base = [TrackResult(track="Track A (Interactive)", passed=False, score=0.50, details={})]
    curr = [
        TrackResult(track="Track A (Interactive)", passed=True, score=1.00, details={}),
        TrackResult(track="Track D (One-Shot Recall)", passed=True, score=1.00, details={}),
    ]
    md = render_markdown_report(curr, baseline=base)
    assert "+50.00%" in md
    assert "Proceed to L3" in md

    md_file = tmp_path / "rep.md"
    json_file = tmp_path / "rep.json"
    export_report(curr, md_out=md_file, json_out=json_file, baseline=base)
    assert md_file.exists()
    data = json.loads(json_file.read_text(encoding="utf-8"))
    assert data["o4_decision"]["proceed_to_l3"] is False

    cli_md = tmp_path / "cli_rep.md"
    assert main(["bench", "--suite", "mini", "--md-out", str(cli_md)]) == 0
    assert "O4 Online Learning Decision Gate" in cli_md.read_text(encoding="utf-8")
