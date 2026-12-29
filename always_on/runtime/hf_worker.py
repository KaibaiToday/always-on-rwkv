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

    def blocked_extra_token_ids(self, recent_text: str, *, in_tool: bool = False) -> list[int]:
        """Return only suffix-completing token IDs beyond the always-blocked base set."""
        blocked_suffixes = self._mask.blocked_prefixes(recent_text, in_tool=in_tool)
        if not blocked_suffixes:
            return []

        base = set(self._always_blocked_in_tool if in_tool else self._always_blocked_normal)
        extra: set[int] = set()
        checked_chars: set[str] = set()
        for sfx in blocked_suffixes:
            if not sfx:
                continue
            ch = sfx[0]
            if ch in checked_chars:
                continue
            checked_chars.add(ch)
            for tid, tok_str in self._by_first_char.get(ch, ()):
                if tid not in base and tid not in extra and not self._mask.is_token_allowed(
                    recent_text, tok_str, in_tool=in_tool
                ):
                    extra.add(tid)
        return sorted(extra)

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
    last_logits: Any = None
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
        normal_ids = [tid for tid in self.logits_filter._always_blocked_normal if 0 <= tid < model_vocab]
        in_tool_ids = [tid for tid in self.logits_filter._always_blocked_in_tool if 0 <= tid < model_vocab]
        self._base_blocked_normal_t = self.torch.tensor(normal_ids, dtype=self.torch.long, device=self.device)
        self._base_blocked_in_tool_t = self.torch.tensor(in_tool_ids, dtype=self.torch.long, device=self.device)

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
            logits_seq = out.logits[0].detach().float()
            per_tok_t = torch.nn.functional.cross_entropy(logits_seq, inp[0], reduction="none")
            per_tok = [float(x) for x in per_tok_t.cpu().tolist()]
            last_logits = logits_seq[-1].clone()
        n = len(token_ids)
        if content_span is not None:
            s, e = content_span
            target = per_tok[max(0, s) : min(n, e)]
        else:
            target = per_tok
        mean_nll = sum(target) / len(target) if target else 0.0

        added_text = self.tokenizer.decode(list(token_ids))
        new_recent = (state.recent_text + added_text)[-64:]
        new_hist = [*(state.recent_tokens or []), *token_ids][-256:]
        in_tool = "<tool>" in new_recent and "</tool>" not in new_recent.split("<tool>")[-1]
        new_state = _HFState(
            past_key_values=out.past_key_values,
            last_logits=last_logits,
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

        torch = self.torch
        with torch.inference_mode():
            if isinstance(state.last_logits, torch.Tensor):
                raw = state.last_logits.to(device=self.device, dtype=torch.float32)
            else:
                raw = torch.as_tensor(state.last_logits, dtype=torch.float32, device=self.device)
            logits = raw.clone()
            vocab_len = logits.shape[-1]

            # I3 forbidden-phrase masking on GPU
            base_t = self._base_blocked_in_tool_t if state.in_tool else self._base_blocked_normal_t
            if base_t.numel() > 0:
                logits.index_fill_(0, base_t, float("-inf"))
            extra_ids = self.logits_filter.blocked_extra_token_ids(state.recent_text, in_tool=state.in_tool)
            if extra_ids:
                valid_extra = [tid for tid in extra_ids if 0 <= tid < vocab_len]
                if valid_extra:
                    extra_t = torch.tensor(valid_extra, dtype=torch.long, device=self.device)
                    logits.index_fill_(0, extra_t, float("-inf"))

            # Repetition penalty on GPU
            if sampling.repetition_penalty != 1.0 and state.recent_tokens:
                uniq_recent = [tid for tid in set(state.recent_tokens) if 0 <= tid < vocab_len]
                if uniq_recent:
                    rep_idx = torch.tensor(uniq_recent, dtype=torch.long, device=self.device)
                    vals = logits.index_select(0, rep_idx)
                    pen = float(sampling.repetition_penalty)
                    penalized = torch.where(vals > 0, vals / pen, vals * pen)
                    logits.index_copy_(0, rep_idx, penalized)

            # Temperature + top_p nucleus sampling on GPU (no full-vocab CPU copy)
            temp = max(1e-5, float(sampling.temperature))
            scaled = logits / temp
            has_finite = torch.isfinite(scaled).any()
            safe_scaled = torch.where(has_finite, scaled, raw.float())
            safe_scaled = torch.nan_to_num(safe_scaled, nan=float("-inf"), posinf=1e4, neginf=float("-inf"))
            probs = torch.nan_to_num(torch.softmax(safe_scaled, dim=-1), nan=0.0, posinf=0.0, neginf=0.0)

            if 0.0 < sampling.top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove_mask = (cum_probs - sorted_probs) >= float(sampling.top_p)
                remove_mask[0] = False
                sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
                sorted_probs[0] = sorted_probs[0].clamp_min(1e-12)
                sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
                next_tok_t = sorted_idx[sampled_pos].view(1, 1)
            else:
                probs = probs.clamp_min(0.0)
                argmax_idx = torch.argmax(safe_scaled).view(1)
                probs = probs.scatter_add(
                    0, argmax_idx, torch.full((1,), 1e-12, device=probs.device, dtype=probs.dtype)
                )
                next_tok_t = torch.multinomial(probs, num_samples=1).view(1, 1)

            out = self.model(input_ids=next_tok_t, past_key_values=state.past_key_values, use_cache=True)
            next_logits = out.logits[0, -1].detach()
            next_id = int(next_tok_t.item())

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
        if state.last_logits is None:
            last_logits_np = None
        elif isinstance(state.last_logits, torch.Tensor):
            last_logits_np = state.last_logits.detach().float().cpu().numpy()
        else:
            last_logits_np = np.array(state.last_logits, copy=True)
        payload = {
            "past_key_values": cpu_kv,
            "last_logits": last_logits_np,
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
        torch = self.torch
        p = snapshot.payload
        last_logits_t = (
            None
            if p["last_logits"] is None
            else torch.as_tensor(p["last_logits"], dtype=torch.float32, device=self.device).clone()
        )
        return _HFState(
            past_key_values=_move_kv_cache(p["past_key_values"], self.device),
            last_logits=last_logits_t,
            recent_text=p["recent_text"],
            recent_tokens=list(p["recent_tokens"]),
            in_tool=bool(p["in_tool"]),
            step=snapshot.step,
        )
