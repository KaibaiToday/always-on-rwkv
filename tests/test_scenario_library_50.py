"""Tests for the 50-scenario benchmark library and report export."""

import json
from pathlib import Path

from always_on.eval.library import build_50_scenarios, run_50_scenario_suite


def test_50_scenario_library_passes_and_exports_reports(tmp_path: Path) -> None:
    lib = build_50_scenarios()
    total = sum(len(v) for v in lib.values())
    assert total == 50

    md_path = tmp_path / "bench50.md"
    json_path = tmp_path / "bench50.json"
    results = run_50_scenario_suite(out_md=md_path, out_json=json_path)

    assert len(results) == 5
    assert all(r.passed is True for r in results)
    assert md_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["o4_decision"]["proceed_to_l3"] is False
