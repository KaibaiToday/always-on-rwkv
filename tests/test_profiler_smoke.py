"""Smoke test for scripts/profile_local_runtime.py."""

from scripts.profile_local_runtime import run_profile


def test_local_runtime_profiler_smoke() -> None:
    metrics = run_profile(episodes_count=50, bm25_queries=5, exec_steps=200)
    assert metrics["tokenizer_load_ms"] > 0.0
    assert metrics["tokenizer_tok_per_sec"] > 0.0
    assert metrics["bm25_ms_per_query"] >= 0.0
    assert metrics["executive_steps_per_sec"] > 0.0
    assert metrics["tracemalloc_peak_mb"] > 0.0
