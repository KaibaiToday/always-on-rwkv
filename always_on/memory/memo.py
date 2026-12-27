"""Fault-tolerant line-based <memo> parser and store (§7.2)."""

from __future__ import annotations

from always_on.core.protocol import MEMO_KEYS, TAG_MEMO_CLOSE, TAG_MEMO_OPEN, sanitize_text


def parse_memo(raw: str) -> dict[str, str]:
    """Parse line-based `key: value` memo body tolerantly.

    Missing keys default to empty string; multiple colons keep everything after
    the first colon; malformed lines without colons are safely ignored.
    """
    result: dict[str, str] = {key: "" for key in MEMO_KEYS}
    for raw_line in raw.splitlines():
        line = sanitize_text(raw_line).strip()
        if not line:
            continue
        sep_idx = -1
        for sep in (":", "："):
            idx = line.find(sep)
            if idx != -1 and (sep_idx == -1 or idx < sep_idx):
                sep_idx = idx
        if sep_idx == -1:
            continue
        key = line[:sep_idx].strip()
        val = line[sep_idx + 1 :].strip()
        if key:
            result[key] = val
    return result


class MemoStore:
    """Stores parsed <memo> snapshots and renders canonical <memo> blocks."""

    def __init__(self) -> None:
        self.history: list[dict[str, str]] = []
        self.latest: dict[str, str] = {key: "" for key in MEMO_KEYS}
        self.latest_raw: str | None = None

    def store_raw(self, raw: str) -> dict[str, str]:
        parsed = parse_memo(raw)
        self.latest = parsed
        self.history.append(parsed)
        self.latest_raw = self.render_latest()
        return parsed

    def render_latest(self) -> str:
        lines = [f"{k}: {self.latest.get(k, '')}" for k in MEMO_KEYS]
        for k, v in self.latest.items():
            if k not in MEMO_KEYS:
                lines.append(f"{k}: {v}")
        return f"{TAG_MEMO_OPEN}\n" + "\n".join(lines) + f"\n{TAG_MEMO_CLOSE}"
