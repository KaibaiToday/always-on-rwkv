"""Unit tests for HybridRecallEngine (BM25 + vector RRF fusion)."""

from pathlib import Path

import numpy as np

from always_on.memory import EpisodicLog, HybridRecallEngine


def _toy_embed(text: str) -> np.ndarray:
    # Deterministic 3D semantic toy embedder: [deadline/report, food, weather]
    v = np.zeros(3, dtype=np.float32)
    if any(k in text for k in ("报告", "deadline", "提交", "截止")):
        v[0] = 1.0
    if any(k in text for k in ("牛肉面", "午饭", "吃")):
        v[1] = 1.0
    if any(k in text for k in ("天气", "下雨")):
        v[2] = 1.0
    return v


def test_hybrid_rrf_retrieves_semantic_and_lexical_matches_verbatim(tmp_path: Path) -> None:
    log = EpisodicLog(tmp_path / "ep.jsonl")
    log.append(timestamp="09:00:00", kind="input", speaker="user", text="周五前必须提交项目", surprise=3.0, z_score=2.5)
    log.append(timestamp="09:05:00", kind="input", speaker="user", text="今天中午吃牛肉面", surprise=2.5, z_score=2.1)
    log.append(timestamp="09:10:00", kind="input", speaker="user", text="外面可能会下雨", surprise=2.6, z_score=2.2)

    eng = HybridRecallEngine(log, embed_fn=_toy_embed, k=2, max_per_hour=5)
    # Query uses "报告截止" (no exact word overlap with "项目", matched via semantic vector)
    hits = eng.retrieve("报告截止时间", now=10.0)
    assert len(hits) >= 1
    assert hits[0].entry_id == 1
    assert hits[0].text == "周五前必须提交项目"
