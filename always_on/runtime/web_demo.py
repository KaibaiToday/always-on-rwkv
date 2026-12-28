"""Stateful interactive web-demo engine for Always-On RWKV (I1-I8 + L1 Episodic Recall)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Sequence

from always_on.core.assembler import StreamAssembler, Tokenizer
from always_on.core.protocol import (
    FORBIDDEN_PHRASES,
    EnvEvent,
    InputEvent,
    RecallItem,
)
from always_on.memory.log import EpisodicLog
from always_on.memory.recall import RecallEngine
from always_on.runtime.hf_worker import ForbiddenPhraseLogitsFilter
from always_on.runtime.parser import StreamParser
from always_on.train.cloud_runner import load_train_config
from always_on.train.lora_sft import (
    install_t4_rwkv7_fallback,
    parse_lora_sft_config,
    should_use_fused_recurrent,
)

GenerateFn = Callable[[list[int], int, float, float], list[int]]
StreamGenerateFn = Callable[[list[int], int, float, float], Iterator[int]]


@dataclass(frozen=True)
class DemoTurnResult:
    """Structured output for a single interactive web-demo turn."""

    user_text: str
    think_text: str
    tool_reply: str
    raw_decoded: str
    full_stream_text: str
    recalled_items: tuple[str, ...]
    forbidden_hits: tuple[str, ...]
    latency_s: float
    generated_tokens: int
    episode_count: int


@dataclass(frozen=True)
class DemoStreamChunk:
    """Incremental or final streaming output for a single web-demo turn."""

    is_final: bool
    think_text: str
    tool_reply: str
    raw_decoded: str
    full_stream_text: str
    recalled_items: tuple[str, ...]
    forbidden_hits: tuple[str, ...]
    latency_s: float
    generated_tokens: int
    episode_count: int


def _extract_think_and_tool(
    decoded: str,
    tool_events: list[str] | None = None,
    *,
    is_final: bool = False,
) -> tuple[str, str]:
    """Split decoded model output into `<think>` monologue and `<tool>` reply."""
    think_text = decoded.split("</think>")[0].strip() if "</think>" in decoded else decoded.strip()
    if tool_events:
        tool_reply = "\n".join(tool_events).strip()
    elif "<tool>" in decoded:
        tool_reply = decoded.split("<tool>", 1)[1].split("</tool>", 1)[0].strip()
    elif is_final:
        tool_reply = decoded.replace("</think>", "").strip() or "（模型未输出有效回复）"
    else:
        tool_reply = ""
    return think_text, tool_reply


class AlwaysOnDemoEngine:
    """Maintains multi-turn Always-On RWKV prompt state, L1 episodic log, and I3 checks."""

    def __init__(
        self,
        *,
        tokenizer: Tokenizer,
        generate_fn: GenerateFn | None = None,
        stream_generate_fn: StreamGenerateFn | None = None,
        log_dir: str | Path | None = None,
        goal: str = "与用户保持自然对话；记住他关心的事；不确定时诚实说明。",
    ) -> None:
        if generate_fn is None and stream_generate_fn is None:
            raise ValueError("Provide either generate_fn or stream_generate_fn")
        self.tokenizer = tokenizer
        self.assembler = StreamAssembler(tokenizer)
        self.generate_fn = generate_fn
        self.stream_generate_fn = stream_generate_fn
        self.goal = goal
        self.log_path = (Path(log_dir) / "demo_episodes.jsonl") if log_dir is not None else None
        self.episodic_log = EpisodicLog(self.log_path)
        self.recall_engine = RecallEngine(self.episodic_log, k=3, max_per_hour=1000)
        self.history: list[tuple[str, str]] = []
        self._event_seq = 0
        self._logs: list[str] = []
        self._turn_streams: list[str] = []
        self._log("BOOT", f"初始化引擎 | goal={self.goal!r} | 已有情景记忆={len(self.episodic_log.all_entries())}")

    def _log(self, stage: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] [{stage}] {message}")
        if len(self._logs) > 200:
            self._logs = self._logs[-200:]

    def logs_text(self, max_lines: int = 80) -> str:
        """Return recent structured engine logs for UI display."""
        return "\n".join(self._logs[-max_lines:])

    def full_stream_text(self, active_turn: str | None = None) -> str:
        """Return full multi-turn raw token stream (prompt + generated outputs)."""
        parts = list(self._turn_streams)
        if active_turn is not None:
            parts.append(active_turn)
        return "\n\n".join(parts)

    def reset(self, goal: str | None = None) -> None:
        """Clear conversation turns (optionally updating `<|goal|>`)."""
        self.history.clear()
        self._turn_streams.clear()
        if goal is not None and goal.strip():
            self.goal = goal.strip()
        self._log("RESET", f"已清空多轮上下文（保留情景记忆） | goal={self.goal!r}")

    def memory_markdown(self) -> str:
        """Render recent episodic memory entries as concise Markdown."""
        entries = self.episodic_log.recent(8)
        if not entries:
            return "_暂无情景记忆写入_"
        lines = [f"- `[#{e.entry_id} {e.timestamp}]` ({e.speaker}) {e.text}" for e in reversed(entries)]
        return "\n".join(lines)

    def _build_prompt_ids(self, user_text: str, recall_hits: Sequence[RecallItem]) -> list[int]:
        now_str = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        segs = [
            self.assembler.render_preamble(goal=self.goal),
            self.assembler.render_env(EnvEvent(t=now_str, idle=0.0, since_memo=0)),
        ]
        if recall_hits:
            r_seg = self.assembler.render_recall(user_text, recall_hits)
            if r_seg is not None:
                segs.append(r_seg)

        for idx, (u_prev, a_prev) in enumerate(self.history[-6:], start=1):
            segs.append(
                self.assembler.render_input(
                    InputEvent(src="user", event_id=f"h{idx}", pri=0, text=u_prev, final=True)
                )
            )
            segs.append(self.assembler.render_think_body("已收到。", forced_close=False))
            segs.append(self.assembler.render_tool(a_prev))

        self._event_seq += 1
        segs.append(
            self.assembler.render_input(
                InputEvent(src="user", event_id=self._event_seq, pri=1, text=user_text, final=True)
            )
        )
        segs.append(self.assembler.open_think())

        ids: list[int] = []
        for seg in segs:
            ids.extend(seg.token_ids)
        return ids

    def respond(
        self,
        user_text: str,
        *,
        goal: str | None = None,
        max_new_tokens: int = 192,
        temperature: float = 0.7,
        top_p: float = 0.8,
    ) -> DemoTurnResult:
        """Run one end-to-end turn with recall injection, generation, and I1/I3 parsing."""
        if goal is not None and goal.strip():
            self.goal = goal.strip()

        now_ts = time.time()
        hits = self.recall_engine.retrieve(user_text, now=now_ts)
        recalled_strs = tuple(f"[#{h.entry_id} {h.timestamp}] {h.text}" for h in hits)
        self._log("INPUT", f"收到输入 len={len(user_text)} chars | text={user_text[:40]!r}")
        hit_ids = [f"#{h.entry_id}" for h in hits]
        self._log("RECALL", f"BM25 检索完成: hits={len(hits)} {hit_ids if hit_ids else ''}".strip())

        prompt_ids = self._build_prompt_ids(user_text, hits)
        prompt_text = self.tokenizer.decode(prompt_ids)
        turn_prefix = f"===== Turn #{self._event_seq} (input-driven) =====\n{prompt_text}"
        self._log("PROMPT", f"组装完成: prompt_tokens={len(prompt_ids)} | history_turns={len(self.history)}")
        t0 = time.perf_counter()
        if self.generate_fn is not None:
            gen_ids = self.generate_fn(prompt_ids, max_new_tokens, temperature, top_p)
        else:
            assert self.stream_generate_fn is not None
            gen_ids = list(self.stream_generate_fn(prompt_ids, max_new_tokens, temperature, top_p))
        latency_s = round(time.perf_counter() - t0, 3)
        tok_s = round(len(gen_ids) / max(latency_s, 1e-3), 1)
        self._log("GENERATE", f"生成完成: tokens={len(gen_ids)} | latency={latency_s:.2f}s | speed={tok_s} tok/s")

        decoded = self.tokenizer.decode(list(gen_ids))
        forbidden_hits = tuple(s for s in FORBIDDEN_PHRASES if s in decoded)

        parser = StreamParser(self.tokenizer)
        parser.on_orchestrator_open_think()
        for tid in gen_ids:
            parser.push(tid)
        tool_events = [ev.text for ev in parser.take_tool_events() if ev.status == "ok"]

        think_text, tool_reply = _extract_think_and_tool(decoded, tool_events, is_final=True)

        i3_flag = "PASS" if not forbidden_hits else f"BLOCKED({list(forbidden_hits)})"
        self._log("PARSER", f"think_chars={len(think_text)} | tool_events={len(tool_events)} | I3={i3_flag}")

        # Log user turn to L1 EpisodicLog for subsequent recall
        entry = self.episodic_log.append(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            kind="input",
            speaker="user",
            text=user_text,
            surprise=2.5,
            z_score=2.5,
            importance=2.5,
        )
        ep_total = len(self.episodic_log.all_entries())
        self._log("MEMORY", f"写入情景日志 #{entry.entry_id} | 累计={ep_total} 条")
        self.history.append((user_text, tool_reply))
        if len(self.history) > 6:
            self.history = self.history[-6:]
        self._turn_streams.append(turn_prefix + decoded)
        if len(self._turn_streams) > 20:
            self._turn_streams = self._turn_streams[-20:]

        return DemoTurnResult(
            user_text=user_text,
            think_text=think_text,
            tool_reply=tool_reply,
            raw_decoded=decoded,
            full_stream_text=self.full_stream_text(),
            recalled_items=recalled_strs,
            forbidden_hits=forbidden_hits,
            latency_s=latency_s,
            generated_tokens=len(gen_ids),
            episode_count=len(self.episodic_log.all_entries()),
        )

    def respond_stream(
        self,
        user_text: str,
        *,
        goal: str | None = None,
        max_new_tokens: int = 192,
        temperature: float = 0.7,
        top_p: float = 0.8,
    ) -> Iterator[DemoStreamChunk]:
        """Stream one turn token-by-token, then commit memory and emit a final chunk."""
        if goal is not None and goal.strip():
            self.goal = goal.strip()

        now_ts = time.time()
        hits = self.recall_engine.retrieve(user_text, now=now_ts)
        recalled_strs = tuple(f"[#{h.entry_id} {h.timestamp}] {h.text}" for h in hits)
        self._log("INPUT", f"收到输入 len={len(user_text)} chars | text={user_text[:40]!r}")
        hit_ids = [f"#{h.entry_id}" for h in hits]
        self._log("RECALL", f"BM25 检索完成: hits={len(hits)} {hit_ids if hit_ids else ''}".strip())

        prompt_ids = self._build_prompt_ids(user_text, hits)
        prompt_text = self.tokenizer.decode(prompt_ids)
        turn_prefix = f"===== Turn #{self._event_seq} (input-driven) =====\n{prompt_text}"
        self._log("PROMPT", f"组装完成: prompt_tokens={len(prompt_ids)} | history_turns={len(self.history)}")
        self._log("STREAM_START", f"开始逐 Token 流式解码 (max_new_tokens={max_new_tokens})")

        t0 = time.perf_counter()
        if self.stream_generate_fn is not None:
            token_iter = self.stream_generate_fn(prompt_ids, max_new_tokens, temperature, top_p)
        else:
            assert self.generate_fn is not None
            token_iter = iter(self.generate_fn(prompt_ids, max_new_tokens, temperature, top_p))

        gen_ids: list[int] = []
        parser = StreamParser(self.tokenizer)
        parser.on_orchestrator_open_think()
        ep_count = len(self.episodic_log.all_entries())

        for tid in token_iter:
            gen_ids.append(tid)
            parser.push(tid)
            decoded = self.tokenizer.decode(gen_ids)
            think_text, tool_reply = _extract_think_and_tool(decoded, is_final=False)
            yield DemoStreamChunk(
                is_final=False,
                think_text=think_text,
                tool_reply=tool_reply,
                raw_decoded=decoded,
                full_stream_text=self.full_stream_text(turn_prefix + decoded),
                recalled_items=recalled_strs,
                forbidden_hits=(),
                latency_s=round(time.perf_counter() - t0, 3),
                generated_tokens=len(gen_ids),
                episode_count=ep_count,
            )

        latency_s = round(time.perf_counter() - t0, 3)
        tok_s = round(len(gen_ids) / max(latency_s, 1e-3), 1)
        self._log("GENERATE", f"流式生成完成: tokens={len(gen_ids)} | latency={latency_s:.2f}s | speed={tok_s} tok/s")

        decoded = self.tokenizer.decode(gen_ids)
        forbidden_hits = tuple(s for s in FORBIDDEN_PHRASES if s in decoded)
        tool_events = [ev.text for ev in parser.take_tool_events() if ev.status == "ok"]
        think_text, tool_reply = _extract_think_and_tool(decoded, tool_events, is_final=True)

        i3_flag = "PASS" if not forbidden_hits else f"BLOCKED({list(forbidden_hits)})"
        self._log("PARSER", f"think_chars={len(think_text)} | tool_events={len(tool_events)} | I3={i3_flag}")

        entry = self.episodic_log.append(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            kind="input",
            speaker="user",
            text=user_text,
            surprise=2.5,
            z_score=2.5,
            importance=2.5,
        )
        ep_total = len(self.episodic_log.all_entries())
        self._log("MEMORY", f"写入情景日志 #{entry.entry_id} | 累计={ep_total} 条")
        self.history.append((user_text, tool_reply))
        if len(self.history) > 6:
            self.history = self.history[-6:]
        self._turn_streams.append(turn_prefix + decoded)
        if len(self._turn_streams) > 20:
            self._turn_streams = self._turn_streams[-20:]

        yield DemoStreamChunk(
            is_final=True,
            think_text=think_text,
            tool_reply=tool_reply,
            raw_decoded=decoded,
            full_stream_text=self.full_stream_text(),
            recalled_items=recalled_strs,
            forbidden_hits=forbidden_hits,
            latency_s=latency_s,
            generated_tokens=len(gen_ids),
            episode_count=ep_total,
        )


def _load_hf_demo_model(
    *,
    train_config_path: str | Path,
    adapter_dir: str | Path | None,
    tokenizer: Tokenizer,
    base_only: bool = False,
) -> tuple[Any, Any, str, str, str | None, ForbiddenPhraseLogitsFilter]:
    """Load HF RWKV-7 model + optional LoRA adapter + I3 logits filter."""
    try:
        import torch
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
    except ImportError as exc:
        raise SystemExit(
            f"Missing cloud GPU inference dependency ({exc}). Install `.[cloud-gpu]`."
        ) from exc

    try:
        import fla  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        pass

    cfg = load_train_config(train_config_path)
    sft_cfg = parse_lora_sft_config(cfg, "S1")
    dtype = torch.bfloat16 if sft_cfg.dtype == "bf16" else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    base_model = AutoModelForCausalLM.from_pretrained(
        sft_cfg.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        major = getattr(props, "major", None)
        smem = getattr(props, "shared_memory_per_block_optin", None) or getattr(
            props, "shared_memory_per_block", None
        )
        if should_use_fused_recurrent(compute_capability_major=major, shared_mem_bytes=smem):
            install_t4_rwkv7_fallback(torch)

    model: Any = base_model
    used_adapter: str | None = None
    if not base_only and adapter_dir and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        used_adapter = str(adapter_dir)

    model.to(device)
    model.eval()

    model_vocab = int(getattr(getattr(model, "config", None), "vocab_size", 65536))
    tok_vocab = getattr(tokenizer, "vocab_size", model_vocab)
    max_vocab = min(model_vocab, tok_vocab)
    i3_filter = ForbiddenPhraseLogitsFilter(
        vocab_decode_fn=lambda tid: tokenizer.decode([tid]) if tid < tok_vocab else "",
        vocab_size=max_vocab,
    )
    return torch, model, device, sft_cfg.base_model, used_adapter, i3_filter


def build_hf_generate_fn(
    *,
    train_config_path: str | Path,
    adapter_dir: str | Path | None,
    tokenizer: Tokenizer,
    base_only: bool = False,
) -> tuple[GenerateFn, str, str | None]:
    """Load HF RWKV-7 1.5B + LoRA adapter on CUDA/CPU and return a `GenerateFn`."""
    from transformers import (
        LogitsProcessor,
        LogitsProcessorList,
        StoppingCriteria,
        StoppingCriteriaList,
    )

    torch, model, device, base_model_name, used_adapter, i3_filter = _load_hf_demo_model(
        train_config_path=train_config_path,
        adapter_dir=adapter_dir,
        tokenizer=tokenizer,
        base_only=base_only,
    )

    def _generate(
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[int]:
        prompt_len = len(prompt_ids)

        class _I3Proc(LogitsProcessor):
            def __call__(self, input_ids: Any, scores: Any) -> Any:
                gen = input_ids[0, prompt_len:].tolist()
                recent = tokenizer.decode(gen[-24:]) if gen else ""
                in_tool = "<tool>" in recent and "</tool>" not in recent.split("<tool>")[-1]
                bad_ids = i3_filter.blocked_token_ids(recent, in_tool=in_tool)
                if bad_ids:
                    scores[:, bad_ids] = float("-inf")
                return scores

        class _StopOnToolClose(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                gen = input_ids[0, prompt_len:].tolist()
                if len(gen) < 3:
                    return False
                return "</tool>" in tokenizer.decode(gen[-12:])

        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        do_sample = temperature > 0.05
        with torch.inference_mode():
            out_ids = model.generate(
                input_ids=input_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=max(0.05, float(temperature)),
                top_p=float(top_p),
                use_cache=True,
                logits_processor=LogitsProcessorList([_I3Proc()]),
                stopping_criteria=StoppingCriteriaList([_StopOnToolClose()]),
            )
        return out_ids[0, prompt_len:].tolist()

    return _generate, base_model_name, used_adapter


def build_hf_stream_generate_fn(
    *,
    train_config_path: str | Path,
    adapter_dir: str | Path | None,
    tokenizer: Tokenizer,
    base_only: bool = False,
) -> tuple[StreamGenerateFn, str, str | None]:
    """Load HF RWKV-7 1.5B + LoRA adapter and return a token-by-token `StreamGenerateFn`."""
    torch, model, device, base_model_name, used_adapter, i3_filter = _load_hf_demo_model(
        train_config_path=train_config_path,
        adapter_dir=adapter_dir,
        tokenizer=tokenizer,
        base_only=base_only,
    )
    eos_token_id = getattr(getattr(model, "config", None), "eos_token_id", None)

    def _stream_generate(
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Iterator[int]:
        gen: list[int] = []
        with torch.inference_mode():
            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            out = model(input_ids=input_tensor, use_cache=True)
            logits = out.logits[:, -1, :]
            past = getattr(out, "past_key_values", None)

            for _ in range(max_new_tokens):
                recent = tokenizer.decode(gen[-24:]) if gen else ""
                in_tool = "<tool>" in recent and "</tool>" not in recent.split("<tool>")[-1]
                bad_ids = i3_filter.blocked_token_ids(recent, in_tool=in_tool)
                if bad_ids:
                    logits = logits.clone()
                    logits[:, bad_ids] = float("-inf")

                if temperature <= 0.05:
                    next_id = int(torch.argmax(logits, dim=-1).item())
                else:
                    scaled = logits / float(temperature)
                    if 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                        probs = torch.softmax(sorted_logits, dim=-1)
                        cumprobs = torch.cumsum(probs, dim=-1)
                        remove_mask = cumprobs > float(top_p)
                        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                        remove_mask[..., 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                        probs = torch.softmax(sorted_logits, dim=-1)
                        sampled_idx = torch.multinomial(probs, num_samples=1)
                        next_id = int(sorted_indices.gather(-1, sampled_idx).item())
                    else:
                        probs = torch.softmax(scaled, dim=-1)
                        next_id = int(torch.multinomial(probs, num_samples=1).item())

                gen.append(next_id)
                yield next_id

                if eos_token_id is not None and next_id == eos_token_id:
                    break
                if len(gen) >= 3 and "</tool>" in tokenizer.decode(gen[-12:]):
                    break

                next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
                if past is not None:
                    out = model(input_ids=next_tensor, past_key_values=past, use_cache=True)
                else:
                    full_tensor = torch.tensor([prompt_ids + gen], dtype=torch.long, device=device)
                    out = model(input_ids=full_tensor, use_cache=False)
                logits = out.logits[:, -1, :]
                past = getattr(out, "past_key_values", None)

    return _stream_generate, base_model_name, used_adapter
