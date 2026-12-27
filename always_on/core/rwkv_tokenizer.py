"""Pure-Python RWKV World byte-level trie tokenizer (zero heavy dependencies)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence


class _TrieNode:
    __slots__ = ("children", "token_id")

    def __init__(self) -> None:
        self.children: dict[int, _TrieNode] = {}
        self.token_id: int | None = None


class RwkvWorldTokenizer:
    """Loads rwkv_vocab_v20230424.json and provides fast longest-match encode/decode."""

    def __init__(self, vocab_path: str | Path) -> None:
        path = Path(vocab_path)
        if not path.exists():
            raise FileNotFoundError(f"Vocab file not found: {path}")

        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected dict in {path}, got {type(raw).__name__}")

        self.vocab_path = path
        self.idx2token: dict[int, bytes] = {0: b""}
        self._root = _TrieNode()

        for k_str, val in raw.items():
            tid = int(k_str)
            tok_bytes = val.encode("utf-8") if isinstance(val, str) else bytes(val)
            self.idx2token[tid] = tok_bytes
            if tok_bytes:
                node = self._root
                for b in tok_bytes:
                    nxt = node.children.get(b)
                    if nxt is None:
                        nxt = _TrieNode()
                        node.children[b] = nxt
                    node = nxt
                node.token_id = tid

    @property
    def vocab_size(self) -> int:
        return len(self.idx2token)

    def encode_bytes(self, data: bytes) -> list[int]:
        """Encode raw bytes using greedy longest-match over the byte trie."""
        out: list[int] = []
        n = len(data)
        i = 0
        root = self._root
        while i < n:
            node = root
            best_id: int | None = None
            best_end = i
            j = i
            while j < n:
                nxt = node.children.get(data[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                if node.token_id is not None:
                    best_id = node.token_id
                    best_end = j
            if best_id is None:
                # Fallback to single-byte token if present (1..256 in RWKV vocab)
                raise KeyError(f"Byte 0x{data[i]:02x} missing from tokenizer trie")
            out.append(best_id)
            i = best_end
        return out

    def encode(self, text: str) -> list[int]:
        """Encode UTF-8 text into RWKV token IDs."""
        if not text:
            return []
        return self.encode_bytes(text.encode("utf-8"))

    def decode_bytes(self, token_ids: Sequence[int]) -> bytes:
        return b"".join(self.idx2token.get(tid, b"") for tid in token_ids)

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode RWKV token IDs back into UTF-8 text."""
        return self.decode_bytes(token_ids).decode("utf-8", errors="replace")
