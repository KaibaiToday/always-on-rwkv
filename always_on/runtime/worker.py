"""ModelWorker abstract contract and deterministic MockWorker for local dev/testing.

All upper layers interact with the underlying RWKV model strictly through ModelWorker
so that local CPU/Mock/Ai00 development and cloud CUDA execution share identical code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class WorkerCapabilities:
    """Declares what features a concrete ModelWorker backend supports."""

    supports_nll: bool = True
    supports_state_snapshot: bool = True
    supports_forbidden_mask: bool = True
    supports_grammar: bool = False
    device: str = "cpu"


@dataclass
class SamplingConfig:
    """Dynamic sampling parameters adjustable by Executive and Immunity layers."""

    temperature: float = 0.9
    top_p: float = 0.6
    repetition_penalty: float = 1.08
    forbidden: tuple[str, ...] = ("<env", "<input", "<recall", "<tool_result", "<abort")
    forbidden_in_tool: tuple[str, ...] = ("<tool",)


@dataclass
class PrefillResult:
    """Result of injecting observation tokens into the recurrent state."""

    state: Any
    nll_mean: float | None = None
    nll_per_token: list[float] | None = None


@dataclass
class StepResult:
    """Result of generating a single token in O(1) time."""

    token_id: int
    state: Any


@dataclass
class StateSnapshot:
    """CPU-side snapshot of recurrent state with version metadata."""

    payload: Any
    step: int
    weight_sha: str
    adapter_sha: str = ""
    tokenizer_sha: str = ""


class ModelWorker(ABC):
    """Unified inference contract (ARCHITECTURE.md §2.3)."""

    @property
    @abstractmethod
    def capabilities(self) -> WorkerCapabilities:
        """Return backend capability flags."""

    @abstractmethod
    def initial_state(self) -> Any:
        """Create a fresh zero/initial recurrent state."""

    @abstractmethod
    def prefill(
        self,
        state: Any,
        token_ids: Sequence[int],
        content_span: tuple[int, int] | None = None,
    ) -> PrefillResult:
        """Inject observation tokens and optionally return content-token NLL."""

    @abstractmethod
    def step(
        self,
        state: Any,
        sampling: SamplingConfig,
        grammar: Any | None = None,
    ) -> StepResult:
        """Generate one next token from the current state."""

    @abstractmethod
    def snapshot(self, state: Any) -> StateSnapshot:
        """Deep-copy state to CPU-side snapshot."""

    @abstractmethod
    def restore(self, snapshot: StateSnapshot) -> Any:
        """Restore live state from a snapshot."""


@dataclass
class _MockState:
    step: int = 0
    history: list[int] = field(default_factory=list)


class MockWorker(ModelWorker):
    """Deterministic in-memory worker for zero-GPU unit tests and simulation."""

    def __init__(
        self,
        scripted_tokens: Sequence[int] = (),
        default_nll: float = 1.5,
        nll_overrides: dict[int, float] | None = None,
        weight_sha: str = "mock-rwkv7-1.5b",
    ) -> None:
        self._script = deque(scripted_tokens)
        self._default_nll = default_nll
        self._nll_overrides = dict(nll_overrides or {})
        self._weight_sha = weight_sha
        self._fallback_token = 1

    @property
    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities(
            supports_nll=True,
            supports_state_snapshot=True,
            supports_forbidden_mask=True,
            supports_grammar=False,
            device="mock",
        )

    def initial_state(self) -> _MockState:
        return _MockState()

    def enqueue_tokens(self, token_ids: Sequence[int]) -> None:
        """Append scripted tokens to be emitted by subsequent step() calls."""
        self._script.extend(token_ids)

    def prefill(
        self,
        state: _MockState,
        token_ids: Sequence[int],
        content_span: tuple[int, int] | None = None,
    ) -> PrefillResult:
        new_state = _MockState(step=state.step + len(token_ids), history=[*state.history, *token_ids])
        per_tok = [self._nll_overrides.get(tid, self._default_nll) for tid in token_ids]
        if content_span is not None:
            start, end = content_span
            target = per_tok[start:end]
        else:
            target = per_tok
        nll_mean = sum(target) / len(target) if target else 0.0
        return PrefillResult(state=new_state, nll_mean=nll_mean, nll_per_token=per_tok)

    def step(
        self,
        state: _MockState,
        sampling: SamplingConfig,
        grammar: Any | None = None,
    ) -> StepResult:
        _ = (sampling, grammar)
        tok = self._script.popleft() if self._script else self._fallback_token
        new_state = _MockState(step=state.step + 1, history=[*state.history, tok])
        return StepResult(token_id=tok, state=new_state)

    def snapshot(self, state: _MockState) -> StateSnapshot:
        copied = _MockState(step=state.step, history=list(state.history))
        return StateSnapshot(
            payload=copied,
            step=state.step,
            weight_sha=self._weight_sha,
            tokenizer_sha="mock-tok",
        )

    def restore(self, snapshot: StateSnapshot) -> _MockState:
        if snapshot.weight_sha != self._weight_sha:
            raise ValueError(
                f"Snapshot weight_sha mismatch: {snapshot.weight_sha} != {self._weight_sha}"
            )
        src: _MockState = snapshot.payload
        return _MockState(step=src.step, history=list(src.history))
