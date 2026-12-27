"""Unit tests for verifiable reward shaping and L3 consolidation guardrails."""

import json
from pathlib import Path

from always_on.train import (
    L3ConsolidationConfig,
    L3ConsolidationPipeline,
    RewardOutcome,
    compute_verifiable_reward,
)


def test_verifiable_reward_shaping_anti_gaming_and_hard_gate() -> None:
    # Ideal trajectory
    good = compute_verifiable_reward(
        RewardOutcome(
            tags_valid=True,
            checklist_score=1.0,
            timely_reply=True,
            silence_correct=True,
            preemption_continued=True,
            think_leak_rate=0.0,
            recall_used_correctly=True,
            rep4=0.05,
            goal_preserved=True,
        )
    )
    assert good.hard_gated is False
    assert good.total > 3.0

    # Invalid tags -> hard gate negative
    bad_tags = compute_verifiable_reward(RewardOutcome(tags_valid=False))
    assert bad_tags.hard_gated is True
    assert bad_tags.total == -2.0

    # Silent-always on a task requiring reply -> penalized heavily
    silent_fail = compute_verifiable_reward(
        RewardOutcome(
            tags_valid=True,
            checklist_score=0.0,
            timely_reply=False,
            silence_correct=False,
        )
    )
    assert silent_fail.total < 0.0

    # High think_leak & repetition -> penalized
    leaky = compute_verifiable_reward(
        RewardOutcome(
            tags_valid=True,
            checklist_score=0.5,
            think_leak_rate=0.8,
            rep4=0.5,
        )
    )
    assert leaky.total < good.total


def test_l3_consolidation_interleaved_replay_and_regression_veto(tmp_path: Path) -> None:
    cand_path = tmp_path / "candidates.jsonl"
    rows = [
        {"t": 1.0, "event": "correction", "text": "不对，应该是A"},
        {"t": 2.0, "event": "repeat", "text": "再说一遍"},
        {"t": 3.0, "event": "preference", "text": "记住我喜欢简洁"},  # filtered out of L3
    ]
    cand_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    pipe = L3ConsolidationPipeline(L3ConsolidationConfig(replay_old_ratio=4, max_regression_drop=0.01))
    old_ids = [f"old_{i}" for i in range(10)]

    # Passing regression -> accepted with 1:4 interleaved ratio (2 new + 8 old = 10)
    plan_ok = pipe.prepare_switch_manifest(
        candidates_path=cand_path,
        old_sample_ids=old_ids,
        adapter_version="adapter_v0001",
        replay_from_checkpoint="memo_12",
        regression_scores={
            "general_before": 0.80,
            "general_after": 0.80,
            "protocol_before": 0.99,
            "protocol_after": 0.99,
            "persona_before": 0.90,
            "persona_after": 0.91,
        },
    )
    assert plan_ok.accepted is True
    assert plan_ok.new_sample_count == 2
    assert plan_ok.old_replay_count == 8
    assert len(plan_ok.interleaved_ids) == 10

    # Regression drop > 1% -> vetoed
    plan_veto = pipe.prepare_switch_manifest(
        candidates_path=cand_path,
        old_sample_ids=old_ids,
        adapter_version="adapter_v0002",
        replay_from_checkpoint="memo_12",
        regression_scores={
            "general_before": 0.80,
            "general_after": 0.75,
            "protocol_before": 0.99,
            "protocol_after": 0.99,
            "persona_before": 0.90,
            "persona_after": 0.90,
        },
    )
    assert plan_veto.accepted is False
    assert plan_veto.regression.veto_reason == "general_drop"
