"""Recurrent state snapshot, version binding, ring buffer, and log replay (ARCHITECTURE.md §9).

Pure Python, zero dependency on always_on.runtime or heavy ML libraries.
"""

from __future__ import annotations

from collections import OrderedDict, deque
import copy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Sequence


def _default_payload_encoder(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _default_payload_decoder(raw: bytes) -> Any:
    return json.loads(raw.decode("utf-8"))


@dataclass(frozen=True)
class StateVersion:
    """Version tuple binding a state tensor to exact model/adapter/tokenizer weights."""

    weight_sha: str
    adapter_sha: str = ""
    tokenizer_sha: str = ""

    def matches(self, other: StateVersion) -> bool:
        """Return True iff weight, adapter, and tokenizer SHAs all match."""
        return (
            self.weight_sha == other.weight_sha
            and self.adapter_sha == other.adapter_sha
            and self.tokenizer_sha == other.tokenizer_sha
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "weight_sha": self.weight_sha,
            "adapter_sha": self.adapter_sha,
            "tokenizer_sha": self.tokenizer_sha,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateVersion:
        return cls(
            weight_sha=str(data["weight_sha"]),
            adapter_sha=str(data.get("adapter_sha", "")),
            tokenizer_sha=str(data.get("tokenizer_sha", "")),
        )


@dataclass
class StateSnapshot:
    """CPU-side snapshot of recurrent state with version and timeline metadata."""

    payload: Any
    step: int
    weight_sha: str
    adapter_sha: str = ""
    tokenizer_sha: str = ""
    wall_clock: float = 0.0
    injected_obs_count: int = 0
    name: str | None = None

    @property
    def version(self) -> StateVersion:
        return StateVersion(
            weight_sha=self.weight_sha,
            adapter_sha=self.adapter_sha,
            tokenizer_sha=self.tokenizer_sha,
        )


class StateManager:
    """Manages ring-buffer snapshots, named checkpoints, disk persistence, and forks."""

    def __init__(
        self,
        version: StateVersion,
        ring_size: int = 8,
        max_named: int = 100,
        disk_dir: str | Path | None = None,
        payload_encoder: Callable[[Any], bytes] | None = None,
        payload_decoder: Callable[[bytes], Any] | None = None,
    ) -> None:
        if ring_size < 1:
            raise ValueError(f"ring_size must be >= 1, got {ring_size}")
        if max_named < 1:
            raise ValueError(f"max_named must be >= 1, got {max_named}")

        self.version = version
        self.ring_size = ring_size
        self.max_named = max_named
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        self._encoder = payload_encoder or _default_payload_encoder
        self._decoder = payload_decoder or _default_payload_decoder

        self._ring: deque[StateSnapshot] = deque(maxlen=ring_size)
        self._named: OrderedDict[str, StateSnapshot] = OrderedDict()

    def _validate_version(self, snapshot: StateSnapshot) -> None:
        if not snapshot.version.matches(self.version):
            raise ValueError(
                f"Snapshot version mismatch: {snapshot.version} != {self.version}"
            )

    @property
    def ring_size_current(self) -> int:
        return len(self._ring)

    def push_ring(self, snapshot: StateSnapshot) -> None:
        """Append a snapshot to the bounded ring buffer after version validation."""
        self._validate_version(snapshot)
        self._ring.append(snapshot)

    def latest_ring(self) -> StateSnapshot | None:
        """Return the most recent ring snapshot, or None if empty."""
        return self._ring[-1] if self._ring else None

    def rollback_to(
        self,
        *,
        target_wall_clock: float | None = None,
        steps_back: int | None = None,
    ) -> StateSnapshot | None:
        """Select a snapshot from the ring buffer by wall_clock or step offset."""
        if not self._ring:
            return None

        if target_wall_clock is not None:
            for snap in reversed(self._ring):
                if snap.wall_clock <= target_wall_clock:
                    return snap
            return self._ring[0]

        if steps_back is not None:
            if steps_back < 0:
                raise ValueError(f"steps_back must be >= 0, got {steps_back}")
            idx = max(0, len(self._ring) - 1 - steps_back)
            return self._ring[idx]

        return self._ring[-1]

    def save_checkpoint(
        self,
        name: str,
        snapshot: StateSnapshot,
        persist: bool = False,
    ) -> Path | None:
        """Save a named checkpoint in memory (with LRU eviction) and optionally to disk."""
        self._validate_version(snapshot)

        if name in self._named:
            self._named.move_to_end(name)
        self._named[name] = snapshot
        while len(self._named) > self.max_named:
            self._named.popitem(last=False)

        if persist and self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
            state_path = self.disk_dir / f"{name}.state"
            meta_path = self.disk_dir / f"{name}.meta.json"

            tmp_state = self.disk_dir / f"{name}.state.tmp"
            tmp_meta = self.disk_dir / f"{name}.meta.json.tmp"

            tmp_state.write_bytes(self._encoder(snapshot.payload))
            meta = {
                "name": name,
                "step": snapshot.step,
                "wall_clock": snapshot.wall_clock,
                "injected_obs_count": snapshot.injected_obs_count,
                **snapshot.version.to_dict(),
            }
            tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            tmp_state.replace(state_path)
            tmp_meta.replace(meta_path)
            return state_path

        return None

    def load_checkpoint(self, name: str) -> StateSnapshot:
        """Load a named checkpoint from memory or disk, validating StateVersion."""
        if name in self._named:
            snap = self._named[name]
            self._validate_version(snap)
            return snap

        if self.disk_dir is not None:
            state_path = self.disk_dir / f"{name}.state"
            meta_path = self.disk_dir / f"{name}.meta.json"
            if state_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                ver = StateVersion.from_dict(meta)
                if not ver.matches(self.version):
                    raise ValueError(
                        f"Disk checkpoint version mismatch: {ver} != {self.version}"
                    )
                payload = self._decoder(state_path.read_bytes())
                snap = StateSnapshot(
                    payload=payload,
                    step=int(meta["step"]),
                    weight_sha=ver.weight_sha,
                    adapter_sha=ver.adapter_sha,
                    tokenizer_sha=ver.tokenizer_sha,
                    wall_clock=float(meta.get("wall_clock", 0.0)),
                    injected_obs_count=int(meta.get("injected_obs_count", 0)),
                    name=name,
                )
                self._named[name] = snap
                while len(self._named) > self.max_named:
                    self._named.popitem(last=False)
                return snap

        raise KeyError(f"Checkpoint not found: {name}")

    def fork(
        self,
        snapshot: StateSnapshot,
        copy_fn: Callable[[Any], Any] | None = None,
    ) -> StateSnapshot:
        """Create an isolated copy of a snapshot for counterfactual branches."""
        self._validate_version(snapshot)
        copied_payload = copy_fn(snapshot.payload) if copy_fn is not None else copy.deepcopy(snapshot.payload)
        return StateSnapshot(
            payload=copied_payload,
            step=snapshot.step,
            weight_sha=snapshot.weight_sha,
            adapter_sha=snapshot.adapter_sha,
            tokenizer_sha=snapshot.tokenizer_sha,
            wall_clock=snapshot.wall_clock,
            injected_obs_count=snapshot.injected_obs_count,
            name=snapshot.name,
        )


def replay_from_log(
    worker: Any,
    token_chunks: Sequence[Sequence[int]],
    base_snapshot: StateSnapshot | None = None,
) -> Any:
    """Reconstruct recurrent state by replaying token chunks through worker.prefill."""
    state = worker.restore(base_snapshot) if base_snapshot is not None else worker.initial_state()
    for chunk in token_chunks:
        if chunk:
            res = worker.prefill(state, chunk)
            state = res.state
    return state
