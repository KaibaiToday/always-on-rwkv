"""Dual-mode HFRwkv7Worker (CPU/CUDA), ForbiddenPhraseLogitsFilter, and parity harness (§2.3).

Uses lazy imports for torch/transformers so zero-GPU environments without torch
can still import, test logits filtering, and verify parity logic cleanly.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from always_on.core.state import StateSnapshot
from always_on.runtime.sampling import ForbiddenPhraseMask
from always_on.runtime.worker import (
    ModelWorker,
    PrefillResult,
    SamplingConfig,
    StepResult,
    WorkerCapabilities,
)


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for HFRwkv7Worker. Install with `.[torch-cpu]` or `.[cloud-gpu]`."
        ) from exc
    return torch


class ForbiddenPhraseLogitsFilter:
    """Masks vocabulary token IDs whose text would complete any forbidden phrase (I3)."""

    def __init__(
        self,
        vocab_decode_fn: Callable[[int], str],
        vocab_size: int,
        forbidden_mask: ForbiddenPhraseMask | None = None,
    ) -> None:
        self._mask = forbidden_mask if forbidden_mask is not None else ForbiddenPhraseMask()
        self._vocab_size = vocab_size
        # Pre-cache token strings and precompute O(1) fast-path & first-char index
        self._token_strs: list[str] = [vocab_decode_fn(tid) for tid in range(vocab_size)]
        self._always_blocked_normal: list[int] = []
        self._always_blocked_in_tool: list[int] = []
        self._by_first_char: dict[str, list[tuple[int, str]]] = {}

        suffix_first_chars: set[str] = set()
        for phrase in self._mask._active_phrases(in_tool=True):
            for i in range(1, len(phrase)):
                suffix_first_chars.add(phrase[i])

        for tid, tok_str in enumerate(self._token_strs):
            if not tok_str:
                continue
            if not self._mask.is_token_allowed("", tok_str, in_tool=False):
                self._always_blocked_normal.append(tid)
            if not self._mask.is_token_allowed("", tok_str, in_tool=True):
                self._always_blocked_in_tool.append(tid)
            if tok_str[0] in suffix_first_chars:
                self._by_first_char.setdefault(tok_str[0], []).append((tid, tok_str))

    def blocked_token_ids(self, recent_text: str, *, in_tool: bool = False) -> list[int]:
        """Return all token IDs that would complete a forbidden phrase (O(1) fast path)."""
        blocked_suffixes = self._mask.blocked_prefixes(recent_text, in_tool=in_tool)
        base = self._always_blocked_in_tool if in_tool else self._always_blocked_normal
        if not blocked_suffixes:
            return list(base)

        bad_set = set(base)
        checked_chars: set[str] = set()
        for sfx in blocked_suffixes:
            if not sfx:
                continue
            ch = sfx[0]
            if ch in checked_chars:
                continue
            checked_chars.add(ch)
            for tid, tok_str in self._by_first_char.get(ch, ()):
                if tid not in bad_set and not self._mask.is_token_allowed(
                    recent_text, tok_str, in_tool=in_tool
                ):
                    bad_set.add(tid)
        return sorted(bad_set)

    def apply_numpy(
        self,
        logits: np.ndarray,
        recent_text: str,
        *,
        in_tool: bool = False,
    ) -> np.ndarray:
        """Return a copy of logits with forbidden token IDs masked to -inf."""
        out = np.array(logits, dtype=np.float32, copy=True)
        for tid in self.blocked_token_ids(recent_text, in_tool=in_tool):
            if 0 <= tid < out.shape[-1]:
                out[..., tid] = -np.inf
        return out


@dataclass
class ParityReport:
    """Comparison between chunk-parallel prefill and step-by-step eager forward."""

    max_logits_diff: float
    max_nll_diff: float
    passed: bool
    token_count: int


def compute_content_span_nll(
    logits_seq: np.ndarray,
    token_ids: Sequence[int],
    content_span: tuple[int, int] | None = None,
) -> tuple[float, list[float]]:
    """Compute per-token and mean NLL over `content_span` using log-softmax."""
    n = len(token_ids)
    if n == 0:
        return 0.0, []

    per_tok: list[float] = []
    for i, tid in enumerate(token_ids):
        row = np.asarray(logits_seq[i], dtype=np.float64)
        m = np.max(row)
        log_sum_exp = m + np.log(np.sum(np.exp(row - m)))
        nll = float(log_sum_exp - row[tid])
        per_tok.append(nll)

    if content_span is not None:
        s, e = content_span
        target = per_tok[max(0, s) : min(n, e)]
    else:
        target = per_tok
    mean_nll = sum(target) / len(target) if target else 0.0
    return mean_nll, per_tok


def check_prefill_eager_parity(
    chunk_logits: np.ndarray,
    eager_logits: np.ndarray,
    token_ids: Sequence[int],
    *,
    tol: float = 1e-2,
) -> ParityReport:
    """Verify chunk-parallel prefill and step-by-step eager logits/NLL match within tol."""
    diff = np.abs(np.asarray(chunk_logits, dtype=np.float64) - np.asarray(eager_logits, dtype=np.float64))
    max_logits_diff = float(np.max(diff)) if diff.size else 0.0

    _, nll_chunk = compute_content_span_nll(chunk_logits, token_ids)
    _, nll_eager = compute_content_span_nll(eager_logits, token_ids)
    max_nll_diff = (
        max(abs(a - b) for a, b in zip(nll_chunk, nll_eager)) if nll_chunk else 0.0
    )
    passed = max_logits_diff <= tol and max_nll_diff <= tol
    return ParityReport(
        max_logits_diff=max_logits_diff,
        max_nll_diff=max_nll_diff,
        passed=passed,
        token_count=len(token_ids),
    )


def _move_kv_cache(obj: Any, device: str, dtype: Any | None = None) -> Any:
    """Recursively move tensor(s) inside HF/FLA KV caches to `device` (and optional `dtype`)."""
    if obj is None:
        return None
    if hasattr(obj, "detach") and hasattr(obj, "to"):
        t = obj.detach()
        return t.to(device=device, dtype=dtype) if dtype is not None else t.to(device=device)
    if hasattr(obj, "states"):
        cloned = copy.copy(obj)
        cloned.states = [_move_kv_cache(s, device, dtype=dtype) for s in obj.states]
        return cloned
    if isinstance(obj, tuple):
        return tuple(_move_kv_cache(x, device, dtype=dtype) for x in obj)
    if isinstance(obj, list):
        return [_move_kv_cache(x, device, dtype=dtype) for x in obj]
    if hasattr(obj, "to"):
        return copy.deepcopy(obj).to(device)
    return copy.deepcopy(obj)


@dataclass
class _HFState:
    past_key_values: Any = None
    last_logits: np.ndarray | None = None
    recent_text: str = ""
    recent_tokens: list[int] | None = None
    in_tool: bool = False
    step: int = 0


class HFRwkv7Worker(ModelWorker):
    """HuggingFace Rwkv7ForCausalLM worker supporting CPU/CUDA, NLL, and fp32 snapshots."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str = "cpu",
        weight_sha: str = "hf-rwkv7-1.5b",
        adapter_sha: str = "",
        tokenizer_sha: str = "rwkv-world",
    ) -> None:
        self.torch = _require_torch()
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.weight_sha = weight_sha
        self.adapter_sha = adapter_sha
        self.tokenizer_sha = tokenizer_sha

        model_vocab = int(getattr(getattr(model, "config", None), "vocab_size", 65536))
        tok_vocab = int(getattr(tokenizer, "vocab_size", model_vocab))
        vocab_size = min(model_vocab, tok_vocab)
        self.logits_filter = ForbiddenPhraseLogitsFilter(
            vocab_decode_fn=lambda tid: self.tokenizer.decode([tid]) if tid < tok_vocab else "",
            vocab_size=vocab_size,
        )

    @property
    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities(
            supports_nll=True,
            supports_state_snapshot=True,
            supports_forbidden_mask=True,
            supports_grammar=False,
            device=self.device,
        )

    def initial_state(self) -> _HFState:
        return _HFState(recent_tokens=[])

    def prefill(
        self,
        state: _HFState,
        token_ids: Sequence[int],
        content_span: tuple[int, int] | None = None,
    ) -> PrefillResult:
        if not token_ids:
            return PrefillResult(state=state, nll_mean=0.0, nll_per_token=[])

        torch = self.torch
        inp = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model(input_ids=inp, past_key_values=state.past_key_values, use_cache=True)
        logits_np = out.logits[0].detach().float().cpu().numpy()
        mean_nll, per_tok = compute_content_span_nll(logits_np, token_ids, content_span=content_span)

        added_text = self.tokenizer.decode(list(token_ids))
        new_recent = (state.recent_text + added_text)[-64:]
        new_hist = [*(state.recent_tokens or []), *token_ids][-256:]
        in_tool = "<tool>" in new_recent and "</tool>" not in new_recent.split("<tool>")[-1]
        new_state = _HFState(
            past_key_values=out.past_key_values,
            last_logits=logits_np[-1],
            recent_text=new_recent,
            recent_tokens=new_hist,
            in_tool=in_tool,
            step=state.step + len(token_ids),
        )
        return PrefillResult(state=new_state, nll_mean=mean_nll, nll_per_token=per_tok)

    def step(
        self,
        state: _HFState,
        sampling: SamplingConfig,
        grammar: Any | None = None,
    ) -> StepResult:
        _ = grammar
        if state.last_logits is None:
            raise RuntimeError("Cannot call step() before prefill() has initialized logits")

        logits = self.logits_filter.apply_numpy(
            state.last_logits, state.recent_text, in_tool=state.in_tool
        )
        # Repetition penalty
        if sampling.repetition_penalty != 1.0 and state.recent_tokens:
            for tid in set(state.recent_tokens):
                if logits[tid] > 0:
                    logits[tid] /= sampling.repetition_penalty
                else:
                    logits[tid] *= sampling.repetition_penalty

        # Temperature + top_p sampling in float64 with safe fallback
        temp = max(1e-5, sampling.temperature)
        scaled = logits.astype(np.float64) / temp
        finite_mask = np.isfinite(scaled)
        if not np.any(finite_mask):
            next_id = int(np.argmax(state.last_logits))
        else:
            scaled = np.where(finite_mask, scaled, -np.inf)
            scaled -= np.max(scaled[finite_mask])
            probs = np.exp(scaled)
            probs = np.where(np.isfinite(probs), probs, 0.0)
            total = float(np.sum(probs))
            if total <= 0.0 or not np.isfinite(total):
                next_id = int(np.argmax(logits))
            else:
                probs /= total
                if 0.0 < sampling.top_p < 1.0:
                    sorted_idx = np.argsort(probs)[::-1]
                    cum = np.cumsum(probs[sorted_idx])
                    cutoff = int(np.searchsorted(cum, sampling.top_p, side="right")) + 1
                    keep = sorted_idx[:cutoff]
                    filtered = np.zeros_like(probs)
                    filtered[keep] = probs[keep]
                    f_sum = float(np.sum(filtered))
                    if f_sum > 0.0 and np.isfinite(f_sum):
                        probs = filtered / f_sum
                probs /= float(np.sum(probs))
                next_id = int(np.random.choice(len(probs), p=probs))

        torch = self.torch
        inp = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model(input_ids=inp, past_key_values=state.past_key_values, use_cache=True)
        next_logits = out.logits[0, -1].detach().float().cpu().numpy()

        tok_text = self.tokenizer.decode([next_id])
        new_recent = (state.recent_text + tok_text)[-64:]
        new_hist = [*(state.recent_tokens or []), next_id][-256:]
        in_tool = "<tool>" in new_recent and "</tool>" not in new_recent.split("<tool>")[-1]
        new_state = _HFState(
            past_key_values=out.past_key_values,
            last_logits=next_logits,
            recent_text=new_recent,
            recent_tokens=new_hist,
            in_tool=in_tool,
            step=state.step + 1,
        )
        return StepResult(token_id=next_id, state=new_state)

    def snapshot(self, state: _HFState) -> StateSnapshot:
        torch = self.torch
        cpu_kv = _move_kv_cache(state.past_key_values, "cpu", dtype=torch.float32)
        payload = {
            "past_key_values": cpu_kv,
            "last_logits": None if state.last_logits is None else np.array(state.last_logits, copy=True),
            "recent_text": state.recent_text,
            "recent_tokens": list(state.recent_tokens or []),
            "in_tool": state.in_tool,
        }
        return StateSnapshot(
            payload=payload,
            step=state.step,
            weight_sha=self.weight_sha,
            adapter_sha=self.adapter_sha,
            tokenizer_sha=self.tokenizer_sha,
        )

    def restore(self, snapshot: StateSnapshot) -> _HFState:
        p = snapshot.payload
        return _HFState(
            past_key_values=_move_kv_cache(p["past_key_values"], self.device),
            last_logits=None if p["last_logits"] is None else np.array(p["last_logits"], copy=True),
            recent_text=p["recent_text"],
            recent_tokens=list(p["recent_tokens"]),
            in_tool=bool(p["in_tool"]),
            step=snapshot.step,
        )
