"""Ai00HttpWorker: ModelWorker adapter for local ai00-server.exe (Vulkan/DX12)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence

import httpx

from always_on.core.assembler import Tokenizer, Utf8ByteTokenizer
from always_on.core.state import StateSnapshot
from always_on.runtime.worker import (
    ModelWorker,
    PrefillResult,
    SamplingConfig,
    StepResult,
    WorkerCapabilities,
)


@dataclass
class _Ai00State:
    text_context: str = ""
    step: int = 0
    buffer: deque[int] = field(default_factory=deque)


class Ai00HttpWorker(ModelWorker):
    """HTTP client worker targeting ai00-server /api/oai/v1/completions.

    Degrades gracefully: does not support NLL surprise, fp32 state snapshots,
    or token-level forbidden-phrase logits masking.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:65530/api/oai",
        api_key: str = "ai00_is_good",
        model: str = "model",
        tokenizer: Tokenizer | None = None,
        prefetch_tokens: int = 8,
        max_context_chars: int = 12000,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.tokenizer: Tokenizer = tokenizer if tokenizer is not None else Utf8ByteTokenizer()
        self.prefetch_tokens = max(1, prefetch_tokens)
        self.max_context_chars = max_context_chars
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    @property
    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities(
            supports_nll=False,
            supports_state_snapshot=False,
            supports_forbidden_mask=False,
            supports_grammar=False,
            device="vulkan/dx12",
        )

    def close(self) -> None:
        self._client.close()

    def initial_state(self) -> _Ai00State:
        return _Ai00State()

    def _trim_context(self, text: str) -> str:
        if len(text) <= self.max_context_chars:
            return text
        return text[-self.max_context_chars :]

    def prefill(
        self,
        state: _Ai00State,
        token_ids: Sequence[int],
        content_span: tuple[int, int] | None = None,
    ) -> PrefillResult:
        _ = content_span
        added = self.tokenizer.decode(token_ids)
        new_ctx = self._trim_context(state.text_context + added)
        # Clear prefetch buffer on any preemption/injection
        new_state = _Ai00State(
            text_context=new_ctx,
            step=state.step + len(token_ids),
            buffer=deque(),
        )
        return PrefillResult(state=new_state, nll_mean=None, nll_per_token=None)

    def _fetch_chunk(self, prompt: str, sampling: SamplingConfig) -> list[int]:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": self.prefetch_tokens,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "presence_penalty": max(0.0, sampling.repetition_penalty - 1.0),
            "stream": False,
        }
        resp = self._client.post("/v1/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        text = choices[0].get("text", "") if choices else ""
        ids = self.tokenizer.encode(text)
        return ids if ids else self.tokenizer.encode("\n")

    def step(
        self,
        state: _Ai00State,
        sampling: SamplingConfig,
        grammar: Any | None = None,
    ) -> StepResult:
        _ = grammar
        buf = deque(state.buffer)
        if not buf:
            buf.extend(self._fetch_chunk(state.text_context, sampling))

        tok = buf.popleft()
        tok_text = self.tokenizer.decode([tok])
        new_ctx = self._trim_context(state.text_context + tok_text)
        new_state = _Ai00State(
            text_context=new_ctx,
            step=state.step + 1,
            buffer=buf,
        )
        return StepResult(token_id=tok, state=new_state)

    def snapshot(self, state: _Ai00State) -> StateSnapshot:
        raise NotImplementedError("Ai00HttpWorker does not support fp32 state snapshots")

    def restore(self, snapshot: StateSnapshot) -> Any:
        raise NotImplementedError("Ai00HttpWorker does not support fp32 state snapshots")
