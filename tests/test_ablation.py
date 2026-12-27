"""Unit tests for automated memory-layer ablation runner."""

from always_on.eval.ablation import render_ablation_markdown, run_memory_ablation


def test_memory_ablation_shows_l1_l2_gain_over_no_memory() -> None:
    entries = run_memory_ablation()
    by_mode = {e.mode: e for e in entries}

    assert by_mode["no_memory"].score == 0.0
    assert by_mode["l1_recall_only"].score == 1.0
    assert by_mode["l1_l2_full"].score == 1.0

    md = render_ablation_markdown(entries)
    assert "no_memory" in md
    assert "l1_l2_full" in md
