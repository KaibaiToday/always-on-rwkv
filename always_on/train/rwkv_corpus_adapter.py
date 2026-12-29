"""Adapter converting official RWKV / HuggingFace chat corpora into Always-On streams."""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Any, Sequence

from always_on.core.assembler import AssembledSegment, StreamAssembler
from always_on.core.protocol import EnvEvent, InputEvent, ToolResultEvent
from always_on.train.llm_synth import _strip_forbidden_tags
from always_on.train.synth import audit_silent_think_masks, validate_trajectory

_RWKV_ROLE_SPLIT_RE = re.compile(r"(?:^|\n\n)(System|User|Assistant)\s*:\s*", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

_DIVERSE_GOALS: tuple[str, ...] = (
    "与用户进行自然、连贯的日常对话；在 <env> 低功耗思考中保持上下文清晰，不编造无关日程。",
    "认真倾听用户问题并给出简洁准确的回应；没有新输入时保持低功耗观察。",
    "记住用户多轮对话中的上下文细节，真诚沟通，不确定时如实说明。",
)


@dataclass(frozen=True)
class DialogueTurn:
    """Normalized single dialogue turn extracted from an RWKV or HF dataset row."""

    user_text: str
    think_text: str
    assistant_text: str


def _split_think_and_reply(raw_assistant: str) -> tuple[str, str]:
    text = raw_assistant.strip()
    m = _THINK_BLOCK_RE.search(text)
    if m:
        think = _strip_forbidden_tags(m.group(1))
        reply = _strip_forbidden_tags(_THINK_BLOCK_RE.sub("", text))
    else:
        think = ""
        reply = _strip_forbidden_tags(text)
    return think, reply


def parse_dialogue_record(record: dict[str, Any]) -> list[DialogueTurn]:
    """Parse native RWKV `text`, `messages`, `conversations`, or `instruction/output` rows."""
    turns: list[DialogueTurn] = []

    if isinstance(record.get("messages"), list):
        pending_user: str | None = None
        for msg in record["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            if role in ("user", "human"):
                pending_user = _strip_forbidden_tags(content)
            elif role in ("assistant", "gpt", "model") and pending_user:
                th, rep = _split_think_and_reply(content)
                if rep:
                    turns.append(DialogueTurn(user_text=pending_user, think_text=th, assistant_text=rep))
                pending_user = None
        return turns

    if isinstance(record.get("conversations"), list):
        pending_user = None
        for msg in record["conversations"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("from", msg.get("role", ""))).strip().lower()
            content = str(msg.get("value", msg.get("content", ""))).strip()
            if not content:
                continue
            if role in ("human", "user"):
                pending_user = _strip_forbidden_tags(content)
            elif role in ("gpt", "assistant", "model") and pending_user:
                th, rep = _split_think_and_reply(content)
                if rep:
                    turns.append(DialogueTurn(user_text=pending_user, think_text=th, assistant_text=rep))
                pending_user = None
        return turns

    if "instruction" in record and "output" in record:
        instr = _strip_forbidden_tags(str(record.get("instruction", "")))
        extra = _strip_forbidden_tags(str(record.get("input", "")))
        user_txt = f"{instr}\n{extra}".strip() if extra else instr
        th, rep = _split_think_and_reply(str(record.get("output", "")))
        if user_txt and rep:
            return [DialogueTurn(user_text=user_txt, think_text=th, assistant_text=rep)]
        return []

    raw_text = record.get("text")
    if isinstance(raw_text, str) and raw_text.strip():
        parts = _RWKV_ROLE_SPLIT_RE.split(raw_text.strip())
        # parts layout: [prefix, role1, body1, role2, body2, ...]
        pending_user = None
        for idx in range(1, len(parts) - 1, 2):
            role = parts[idx].strip().lower()
            body = parts[idx + 1].strip()
            if not body:
                continue
            if role == "user":
                pending_user = _strip_forbidden_tags(body)
            elif role == "assistant" and pending_user:
                th, rep = _split_think_and_reply(body)
                if rep:
                    turns.append(DialogueTurn(user_text=pending_user, think_text=th, assistant_text=rep))
                pending_user = None
        return turns

    return []


def _format_hms(total_sec: int) -> str:
    sec = total_sec % 86400
    return f"{(sec // 3600) % 24:02d}:{(sec // 60) % 60:02d}:{sec % 60:02d}"


def adapt_dialogue_to_always_on_segments(
    turns: Sequence[DialogueTurn],
    assembler: StreamAssembler,
    *,
    seed: int = 0,
    include_silent_ticks: bool = True,
    max_turns: int = 4,
) -> list[AssembledSegment]:
    """Convert normalized dialogue turns into an I1-I8 & silent-mask validated segment stream."""
    if not turns:
        raise ValueError("Cannot adapt empty dialogue turns")

    rng = random.Random(seed)
    chosen = list(turns[:max_turns])
    goal = _DIVERSE_GOALS[seed % len(_DIVERSE_GOALS)]
    segs: list[AssembledSegment] = [assembler.render_preamble(goal=goal)]

    clock_sec = (8 * 3600) + ((seed * 97) % 36000)
    tok_acc = 0
    since_memo = 0

    dt0 = round(rng.uniform(2.0, 25.0), 1)
    segs.append(
        assembler.render_env(
            EnvEvent(t=_format_hms(clock_sec), dt=dt0, idle=round(dt0 + 5.0, 1), tok=0, since_memo=0)
        )
    )
    if include_silent_ticks:
        segs.append(
            assembler.render_think_body(
                "收到 env 系统时钟心跳，还没有用户 input，保持低功耗观察与沉默。",
                forced_close=True,
            )
        )

    for idx, turn in enumerate(chosen, start=1):
        if idx > 1:
            gap_s = rng.randint(15, 180)
            clock_sec += gap_s
            tok_acc += len(turn.user_text) // 2 + 12
            since_memo += tok_acc
            if include_silent_ticks:
                segs.append(
                    assembler.render_env(
                        EnvEvent(
                            t=_format_hms(clock_sec),
                            dt=float(gap_s),
                            idle=float(gap_s),
                            tok=tok_acc,
                            since_memo=since_memo,
                        )
                    )
                )
                segs.append(
                    assembler.render_think_body(
                        "时钟心跳更新，用户尚未继续发言，维持上下文记忆并保持沉默。",
                        forced_close=True,
                    )
                )

        segs.append(assembler.render_input(InputEvent(src="user", event_id=idx, pri=0, text=turn.user_text)))
        think_txt = turn.think_text or f"收到用户第{idx}轮消息，结合上下文直接给出自然、准确的回复。"
        segs.append(assembler.render_think_body(think_txt, forced_close=False))
        segs.append(assembler.render_tool(turn.assistant_text))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=idx)))

    violations = validate_trajectory(segs)
    if violations:
        raise ValueError(f"I1-I8 validation failed: {violations}")
    mask_issues = audit_silent_think_masks(segs)
    if mask_issues:
        raise ValueError(f"Silent think mask audit failed: {mask_issues}")
    return segs


def adapt_dialogue_to_rl_prompt_record(
    turns: Sequence[DialogueTurn],
    *,
    seed: int = 0,
    max_turns: int = 3,
) -> dict[str, Any] | None:
    """Export a multi-turn RL prompt record (prior turns + <env> ticks + final <input>)."""
    if len(turns) < 1:
        return None
    chosen = list(turns[:max_turns])
    goal = _DIVERSE_GOALS[seed % len(_DIVERSE_GOALS)]
    clock_sec = (9 * 3600) + ((seed * 73) % 36000)
    history = [
        {
            "user": t.user_text,
            "think": t.think_text or "理解用户意图并简明回应。",
            "tool": t.assistant_text,
            "t": _format_hms(clock_sec + i * 45),
        }
        for i, t in enumerate(chosen[:-1])
    ]
    final_turn = chosen[-1]
    return {
        "sample_id": f"rwkv_rl_{seed}",
        "goal": goal,
        "history": history,
        "env_t": _format_hms(clock_sec + len(history) * 45 + 30),
        "final_input": final_turn.user_text,
        "reference_reply": final_turn.assistant_text,
    }
