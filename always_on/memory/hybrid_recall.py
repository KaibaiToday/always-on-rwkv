"""Hybrid BM25 + Vector Reciprocal Rank Fusion (RRF) recall engine (§7.3, Invariant I8)."""

from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

from always_on.core.protocol import RecallItem
from always_on.memory.log import EpisodicLog
from always_on.memory.recall import RecallEngine


class HybridRecallEngine:
    """Combines BM25 (CPU) with an injectable numpy embedder using RRF.

    Strictly returns verbatim RecallItems from EpisodicLog (Invariant I8).
    """

    def __init__(
        self,
        log: EpisodicLog,
        embed_fn: Callable[[str], np.ndarray],
        *,
        k: int = 3,
        max_per_hour: int = 120,
        rrf_k: int = 60,
    ) -> None:
        self.log = log
        self.embed_fn = embed_fn
        self.k = k
        self.max_per_hour = max_per_hour
        self.rrf_k = rrf_k
        self._bm25 = RecallEngine(log, k=max(k * 2, 6), max_per_hour=max_per_hour)
        self._call_timestamps: deque[float] = deque()
        self._vec_cache: dict[int, np.ndarray] = {}

    def _embed_norm(self, text: str) -> np.ndarray:
        vec = np.asarray(self.embed_fn(text), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-9 else vec

    def retrieve(self, query: str, *, now: float, k: int | None = None) -> list[RecallItem]:
        """Fuse BM25 and cosine-similarity rankings via RRF within hourly budget."""
        while self._call_timestamps and (now - self._call_timestamps[0]) > 3600.0:
            self._call_timestamps.popleft()
        if len(self._call_timestamps) >= self.max_per_hour:
            return []

        entries = self.log.all_entries()
        if not entries or not query.strip():
            return []

        self._call_timestamps.append(now)
        top_k = self.k if k is None else k

        bm25_hits = self._bm25.retrieve(query, now=now, k=max(top_k * 2, 6))
        bm25_rank = {item.entry_id: rank + 1 for rank, item in enumerate(bm25_hits)}

        q_vec = self._embed_norm(query)
        vec_scored: list[tuple[float, int]] = []
        entry_by_id = {e.entry_id: e for e in entries}
        for e in entries:
            if e.entry_id not in self._vec_cache:
                self._vec_cache[e.entry_id] = self._embed_norm(e.text)
            sim = float(np.dot(q_vec, self._vec_cache[e.entry_id]))
            vec_scored.append((sim, e.entry_id))
        vec_scored.sort(key=lambda pair: pair[0], reverse=True)
        vec_rank = {eid: rank + 1 for rank, (sim, eid) in enumerate(vec_scored) if sim > 0.0}

        candidate_ids = set(bm25_rank.keys()) | set(vec_rank.keys())
        fused: list[tuple[float, int]] = []
        for eid in candidate_ids:
            score = 0.0
            if eid in bm25_rank:
                score += 1.0 / (self.rrf_k + bm25_rank[eid])
            if eid in vec_rank:
                score += 1.0 / (self.rrf_k + vec_rank[eid])
            fused.append((score, eid))

        fused.sort(key=lambda pair: (pair[0], entry_by_id[pair[1]].importance), reverse=True)
        results: list[RecallItem] = []
        for _, eid in fused[:top_k]:
            e = entry_by_id[eid]
            results.append(
                RecallItem(
                    entry_id=e.entry_id,
                    timestamp=e.timestamp,
                    speaker=e.speaker,
                    text=e.text,
                )
            )
        return results
