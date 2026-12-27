"""Pure-CPU BM25 <recall> engine returning strictly verbatim log entries (I8, §7.3)."""

from __future__ import annotations

from collections import deque
import re

from rank_bm25 import BM25Okapi

from always_on.core.protocol import RecallItem
from always_on.memory.log import EpisodicLog

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text into ASCII words + CJK unigrams & bigrams."""
    base = _TOKEN_RE.findall(text.lower())
    tokens = list(base)
    cjk_chars = [ch for ch in base if len(ch) == 1 and "\u4e00" <= ch <= "\u9fff"]
    for i in range(len(cjk_chars) - 1):
        tokens.append(cjk_chars[i] + cjk_chars[i + 1])
    return tokens


class RecallEngine:
    """BM25 episodic retriever respecting hourly call budgets and verbatim I8."""

    def __init__(
        self,
        log: EpisodicLog,
        *,
        k: int = 3,
        max_per_hour: int = 120,
    ) -> None:
        self.log = log
        self.k = k
        self.max_per_hour = max_per_hour
        self._call_timestamps: deque[float] = deque()

    def retrieve(self, query: str, *, now: float, k: int | None = None) -> list[RecallItem]:
        """Retrieve top-k verbatim RecallItems matching `query` within hourly budget."""
        while self._call_timestamps and (now - self._call_timestamps[0]) > 3600.0:
            self._call_timestamps.popleft()
        if len(self._call_timestamps) >= self.max_per_hour:
            return []

        entries = self.log.all_entries()
        if not entries:
            return []

        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        self._call_timestamps.append(now)
        top_k = self.k if k is None else k

        corpus = [tokenize_for_bm25(e.text) for e in entries]
        q_set = set(q_tokens)

        if len(entries) <= 2:
            # Tiny corpus fallback: BM25Okapi IDF is <= 0 when df/N >= 0.5
            scored = [
                (len(q_set & set(doc_toks)), idx)
                for idx, doc_toks in enumerate(corpus)
            ]
        else:
            bm25 = BM25Okapi(corpus)
            scores = bm25.get_scores(q_tokens)
            scored = [(float(scores[idx]), idx) for idx in range(len(entries))]
            # If all BM25 scores are <= 0 (e.g. high-df query terms), fallback to overlap
            if all(s <= 0.0 for s, _ in scored):
                scored = [
                    (float(len(q_set & set(doc_toks))), idx)
                    for idx, doc_toks in enumerate(corpus)
                ]

        scored.sort(key=lambda pair: (pair[0], entries[pair[1]].importance), reverse=True)
        hits: list[RecallItem] = []
        for score, idx in scored:
            if score <= 0.0:
                continue
            e = entries[idx]
            hits.append(
                RecallItem(
                    entry_id=e.entry_id,
                    timestamp=e.timestamp,
                    speaker=e.speaker,
                    text=e.text,
                )
            )
            if len(hits) >= top_k:
                break
        return hits
