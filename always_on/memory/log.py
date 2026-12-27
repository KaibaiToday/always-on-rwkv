"""Append-only JSONL episodic memory log (§7.3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class EpisodicEntry:
    """Single verbatim episodic record."""

    entry_id: int
    timestamp: str
    kind: Literal["input", "output", "tool_result"]
    speaker: str
    text: str
    surprise: float
    z_score: float
    event: str = "none"
    importance: float = 0.0
    state_snapshot_id: str = ""


class EpisodicLog:
    """Append-only JSONL log with monotonic entry IDs."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._entries: list[EpisodicEntry] = []
        self._next_id = 1
        if self.path is not None and self.path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        assert self.path is not None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            entry = EpisodicEntry(**raw)
            self._entries.append(entry)
            self._next_id = max(self._next_id, entry.entry_id + 1)

    def append(
        self,
        *,
        timestamp: str,
        kind: Literal["input", "output", "tool_result"],
        speaker: str,
        text: str,
        surprise: float,
        z_score: float,
        event: str = "none",
        importance: float = 0.0,
        state_snapshot_id: str = "",
    ) -> EpisodicEntry:
        """Append a verbatim entry to memory and optional JSONL file."""
        entry = EpisodicEntry(
            entry_id=self._next_id,
            timestamp=timestamp,
            kind=kind,
            speaker=speaker,
            text=text,
            surprise=surprise,
            z_score=z_score,
            event=event,
            importance=importance,
            state_snapshot_id=state_snapshot_id,
        )
        self._next_id += 1
        self._entries.append(entry)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        return entry

    def all_entries(self) -> list[EpisodicEntry]:
        return list(self._entries)

    def recent(self, n: int) -> list[EpisodicEntry]:
        if n <= 0:
            return []
        return self._entries[-n:]
