"""Expression Outbox with rate limiting, deduplication, idempotency, and audit (§6.3)."""

from __future__ import annotations

from collections import deque
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
from typing import Callable

from always_on.core.protocol import ToolResultEvent, sanitize_text


class Outbox:
    """Single-channel orchestrator output gatekeeper (Invariant I6)."""

    def __init__(
        self,
        *,
        min_interval_s: float = 2.0,
        max_per_minute: int = 12,
        max_chars: int = 800,
        dedup_similarity: float = 0.9,
        dedup_window: int = 5,
        idempotency_window_s: float = 5.0,
        audit_log_path: str | Path | None = None,
        sink: Callable[[str], None] | None = None,
    ) -> None:
        self.min_interval_s = min_interval_s
        self.max_per_minute = max_per_minute
        self.max_chars = max_chars
        self.dedup_similarity = dedup_similarity
        self.dedup_window = dedup_window
        self.idempotency_window_s = idempotency_window_s
        self.audit_log_path = Path(audit_log_path) if audit_log_path is not None else None
        self._sink = sink

        self._last_sent_ts: float | None = None
        self._sent_timestamps: deque[float] = deque()
        self._recent_texts: deque[str] = deque(maxlen=dedup_window)
        self._idempotency_cache: dict[str, float] = {}
        self.delivered_history: list[str] = []

    def _write_audit(self, record: dict[str, object]) -> None:
        if self.audit_log_path is None:
            return
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def send(
        self,
        text: str,
        now: float,
        event_id: str | int | None = None,
    ) -> ToolResultEvent:
        """Validate, rate-limit, deduplicate, and deliver plain text output."""
        cleaned = sanitize_text(text)
        if cleaned.strip() == "":
            res = ToolResultEvent(status="empty", event_id=event_id)
            self._write_audit({"t": now, "id": event_id, "status": res.status, "text": ""})
            return res

        truncated = False
        if len(cleaned) > self.max_chars:
            cleaned = cleaned[: self.max_chars]
            truncated = True

        # Idempotency check (exact hash within idempotency_window_s)
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        expired = [k for k, ts in self._idempotency_cache.items() if (now - ts) > self.idempotency_window_s]
        for k in expired:
            del self._idempotency_cache[k]
        if digest in self._idempotency_cache:
            res = ToolResultEvent(status="duplicate", event_id=event_id, truncated=truncated)
            self._write_audit({"t": now, "id": event_id, "status": res.status, "text": cleaned})
            return res

        # Rate limit checks
        while self._sent_timestamps and (now - self._sent_timestamps[0]) > 60.0:
            self._sent_timestamps.popleft()
        if (
            self._last_sent_ts is not None and (now - self._last_sent_ts) < self.min_interval_s
        ) or len(self._sent_timestamps) >= self.max_per_minute:
            res = ToolResultEvent(
                status="rejected", event_id=event_id, reason="rate_limit", truncated=truncated
            )
            self._write_audit(
                {"t": now, "id": event_id, "status": res.status, "reason": res.reason, "text": cleaned}
            )
            return res

        # Similarity deduplication against recent delivered texts
        for prev in self._recent_texts:
            ratio = SequenceMatcher(None, cleaned, prev).ratio()
            if ratio > self.dedup_similarity:
                res = ToolResultEvent(
                    status="rejected", event_id=event_id, reason="duplicate", truncated=truncated
                )
                self._write_audit(
                    {"t": now, "id": event_id, "status": res.status, "reason": res.reason, "text": cleaned}
                )
                return res

        # Deliver
        if self._sink is not None:
            try:
                self._sink(cleaned)
            except Exception as exc:
                res = ToolResultEvent(
                    status="failed",
                    event_id=event_id,
                    reason=type(exc).__name__,
                    truncated=truncated,
                )
                self._write_audit(
                    {"t": now, "id": event_id, "status": res.status, "reason": res.reason, "text": cleaned}
                )
                return res

        self._last_sent_ts = now
        self._sent_timestamps.append(now)
        self._recent_texts.append(cleaned)
        self._idempotency_cache[digest] = now
        self.delivered_history.append(cleaned)

        res = ToolResultEvent(status="delivered", event_id=event_id, truncated=truncated)
        self._write_audit(
            {"t": now, "id": event_id, "status": res.status, "truncated": truncated, "text": cleaned}
        )
        return res
