"""LLM-assisted Magpie corpus synthesis for Always-On RWKV (I1-I8 validated)."""

from __future__ import annotations

import json
import os
import random
import re
from typing import Any

from always_on.core.assembler import AssembledSegment, StreamAssembler
from always_on.core.protocol import (
    FORBIDDEN_PHRASES,
    EnvEvent,
    InputEvent,
    RecallItem,
    ToolResultEvent,
)
from always_on.train.synth import TaskType, sample_log_uniform_dt, validate_trajectory

DISALLOWED_MODEL_PREFIXES: tuple[str, ...] = ("hiyo-gpt/",)

_QUOTA_KEYWORDS: tuple[str, ...] = (
    "quota",
    "insufficient",
    "balance",
    "credit",
    "rate limit",
    "exceeded",
    "exhausted",
    "limit reached",
    "额度",
    "余额",
    "耗尽",
    "用完",
)


class QuotaExhaustedError(RuntimeError):
    """Raised when the Magpie LLM API reports quota/balance/rate-limit exhaustion."""


def is_quota_error(status_code: int | None, message: str) -> bool:
    """Return True if an HTTP status or error payload indicates exhausted quota."""
    if status_code in (402, 429):
        return True
    lower = message.lower()
    return any(kw in lower for kw in _QUOTA_KEYWORDS)


def validate_model_id(model: str) -> str:
    """Enforce model allow/block policy (explicitly blocking `hiyo-gpt/*`)."""
    cleaned = model.strip()
    if not cleaned:
        raise ValueError("Model ID must not be empty")
    lower = cleaned.lower()
    for prefix in DISALLOWED_MODEL_PREFIXES:
        if lower.startswith(prefix.lower()):
            raise ValueError(f"Model {cleaned!r} is disabled by policy ({prefix}*)")
    return cleaned


def _strip_forbidden_tags(text: str) -> str:
    out = text.strip()
    for tag in (*FORBIDDEN_PHRASES, "<think>", "</think>", "<tool>", "</tool>", "<memo>", "</memo>"):
        out = out.replace(tag, "")
    return out.strip()


def parse_llm_json_array(raw_text: str) -> list[dict[str, Any]]:
    """Extract and parse a JSON array of scenario dicts from an LLM response."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON array found in LLM output")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, list):
        raise ValueError("Parsed JSON root is not a list")
    return [row for row in data if isinstance(row, dict)]


def build_synthesis_prompt(task_type: TaskType, domain: str, count: int) -> str:
    """Build a concise structured synthesis prompt for a given task type & domain."""
    common = (
        f"你正在为常驻思考型 AI 智能体生成高质量中文/双语训练场景，主题领域：【{domain}】。\n"
        f"请严格输出一个包含 {count} 个对象的 JSON 数组，不要输出任何额外解释或 markdown 之外的文字。\n"
        "所有字符串字段均为纯文本，严禁包含任何 XML/HTML 标签（如 <think> <tool> <input> <recall> <env> 等）。\n"
        "回复风格要求：自然、真诚、简练、像可靠的人类助手；遇到没有实时数据或隐私未知问题时必须诚实说明不知道，绝不编造。\n"
    )
    if task_type == "T1":
        schema = (
            '任务类型 T1（自然对话/多轮交互）：每个对象包含字段：\n'
            '{"goal": "一句话长期目标", "pre_think": "收到消息前的简短内心观察", '
            '"user_text": "用户第一句话", "reply_think": "简短思考如何回应", "tool_reply": "给用户的自然简洁回复", '
            '"user_text_2": "用户追问（可为空字符串）", "reply_think_2": "第二轮思考（可为空）", "tool_reply_2": "第二轮回复（可为空）"}'
        )
    elif task_type == "T2":
        schema = (
            '任务类型 T2（思考中途被用户打断并吸收新信息）：每个对象包含字段：\n'
            '{"goal": "一句话目标", "full_thought": "25-45字的完整思考句（将被随机截断）", '
            '"interrupt_text": "用户突然发来的插话或变更", "recovery_think": "承接刚才被打断思路并吸收新信息的思考", '
            '"tool_reply": "确认新信息的自然回复"}'
        )
    elif task_type == "T3":
        schema = (
            '任务类型 T3（保持沉默与限流克制）：每个对象包含字段：\n'
            '{"goal": "一句话目标", "idle_think": "空闲时决定先不打扰用户的思考", '
            '"user_text": "用户简短发问", "reply_think": "决定简短直答的思考", "tool_reply": "极简准确回复", '
            '"rate_limited_think": "若输出被限流拒绝，冷静等待不刷屏的思考"}'
        )
    elif task_type == "T4":
        schema = (
            '任务类型 T4（长程记忆固化与软重置冷续接）：每个对象包含字段：\n'
            '{"goal": "一句话目标", "pre_memo_think": "准备整理固化记忆的思考", '
            '"memo": {"目标": "...", "进展": "...", "待办": "...", "用户": "..."}, '
            '"post_reset_think": "软重置后承接目标、不重复寒暄的思考"}'
        )
    else:
        schema = (
            '任务类型 T5（情景召回：1/3命中、1/3未命中诚实拒答、1/3噪声忽略）：每个对象包含字段：\n'
            '{"mode": "hit 或 miss 或 noise", "goal": "一句话目标", '
            '"fact_text": "历史日志原文（miss可为空）", "query_kw": "检索关键词（miss可为空）", '
            '"user_text": "用户提问", "reply_think": "判断是否命中检索并决定诚实回答的思考", "tool_reply": "准确诚实的回复"}'
        )
    return common + schema


def _synth_env(rng: random.Random, t_sec: int, tok: int, since_memo: int) -> EnvEvent:
    hh = (8 + (t_sec // 3600)) % 24
    mm = (t_sec // 60) % 60
    ss = t_sec % 60
    return EnvEvent(
        t=f"{hh:02d}:{mm:02d}:{ss:02d}",
        dt=sample_log_uniform_dt(rng),
        idle=sample_log_uniform_dt(rng),
        tok=tok,
        since_memo=since_memo,
        ch="sensor:idle" if rng.random() < 0.15 else None,
    )


def spec_to_segments(
    task_type: TaskType,
    spec: dict[str, Any],
    assembler: StreamAssembler,
    *,
    seed: int = 0,
) -> list[AssembledSegment]:
    """Convert an LLM-generated JSON spec into validated Always-On RWKV segments."""
    rng = random.Random(seed)
    goal = _strip_forbidden_tags(str(spec.get("goal") or "与用户保持自然对话；记住他关心的事；空闲时整理思路。"))
    segs: list[AssembledSegment] = [assembler.render_preamble(goal=goal)]

    if task_type == "T1":
        pre_think = _strip_forbidden_tags(str(spec.get("pre_think") or ""))
        u1 = _strip_forbidden_tags(str(spec.get("user_text") or ""))
        t1 = _strip_forbidden_tags(str(spec.get("reply_think") or ""))
        r1 = _strip_forbidden_tags(str(spec.get("tool_reply") or ""))
        if not (u1 and t1 and r1):
            raise ValueError("Incomplete T1 spec")
        segs.append(assembler.render_env(_synth_env(rng, 10 + seed * 11, 0, 0)))
        if pre_think:
            segs.append(assembler.render_think_body(pre_think, forced_close=False))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=u1)))
        segs.append(assembler.render_think_body(t1, forced_close=False))
        segs.append(assembler.render_tool(r1))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1)))

        u2 = _strip_forbidden_tags(str(spec.get("user_text_2") or ""))
        t2 = _strip_forbidden_tags(str(spec.get("reply_think_2") or ""))
        r2 = _strip_forbidden_tags(str(spec.get("tool_reply_2") or ""))
        if u2 and t2 and r2:
            segs.append(assembler.render_input(InputEvent(src="user", event_id=2, pri=0, text=u2)))
            segs.append(assembler.render_think_body(t2, forced_close=False))
            segs.append(assembler.render_tool(r2))
            segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=2)))

    elif task_type == "T2":
        full_thought = _strip_forbidden_tags(str(spec.get("full_thought") or ""))
        interrupt = _strip_forbidden_tags(str(spec.get("interrupt_text") or ""))
        rec_think = _strip_forbidden_tags(str(spec.get("recovery_think") or ""))
        reply = _strip_forbidden_tags(str(spec.get("tool_reply") or ""))
        if len(full_thought) < 10 or not (interrupt and rec_think and reply):
            raise ValueError("Incomplete T2 spec")
        cut = rng.randint(4, len(full_thought) - 4)
        segs.append(assembler.render_think_body(full_thought[:cut], forced_close=True))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=interrupt)))
        segs.append(assembler.render_think_body(rec_think, forced_close=False))
        segs.append(assembler.render_tool(reply))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1)))

    elif task_type == "T3":
        idle_t = _strip_forbidden_tags(str(spec.get("idle_think") or ""))
        u1 = _strip_forbidden_tags(str(spec.get("user_text") or ""))
        t1 = _strip_forbidden_tags(str(spec.get("reply_think") or ""))
        r1 = _strip_forbidden_tags(str(spec.get("tool_reply") or ""))
        rl_t = _strip_forbidden_tags(str(spec.get("rate_limited_think") or ""))
        if not (idle_t and u1 and t1 and r1 and rl_t):
            raise ValueError("Incomplete T3 spec")
        segs.append(assembler.render_env(_synth_env(rng, 100 + seed * 17, 40, 200)))
        segs.append(assembler.render_think_body(idle_t, forced_close=False))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=u1)))
        segs.append(assembler.render_think_body(t1, forced_close=False))
        segs.append(assembler.render_tool(r1))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="rejected", event_id=1, reason="rate_limit")))
        segs.append(assembler.render_think_body(rl_t, forced_close=False))

    elif task_type == "T4":
        pre_m = _strip_forbidden_tags(str(spec.get("pre_memo_think") or ""))
        memo_raw = spec.get("memo")
        post_t = _strip_forbidden_tags(str(spec.get("post_reset_think") or ""))
        if not (pre_m and isinstance(memo_raw, dict) and post_t):
            raise ValueError("Incomplete T4 spec")
        memo = {
            k: _strip_forbidden_tags(str(memo_raw.get(k) or ""))
            for k in ("目标", "进展", "待办", "用户")
        }
        if not all(memo.values()):
            raise ValueError("Incomplete T4 memo fields")
        segs.append(assembler.render_env(EnvEvent(t="09:15:00", dt=2.0, idle=300.0, tok=120, since_memo=16100, budget="memo_due")))
        segs.append(assembler.render_think_body(pre_m, forced_close=False))
        segs.append(assembler.render_memo(memo))
        segs.append(assembler.render_env(EnvEvent(t="09:15:02", dt=2.0, idle=302.0, tok=0, since_memo=0)))
        segs.append(assembler.render_think_body(post_t, forced_close=False))

    elif task_type == "T5":
        mode = str(spec.get("mode") or "").strip().lower()
        fact = _strip_forbidden_tags(str(spec.get("fact_text") or ""))
        kw = _strip_forbidden_tags(str(spec.get("query_kw") or "记录"))
        u1 = _strip_forbidden_tags(str(spec.get("user_text") or ""))
        t1 = _strip_forbidden_tags(str(spec.get("reply_think") or ""))
        r1 = _strip_forbidden_tags(str(spec.get("tool_reply") or ""))
        if mode not in ("hit", "miss", "noise") or not (u1 and t1 and r1):
            raise ValueError("Incomplete T5 spec")
        if mode in ("hit", "noise"):
            if not fact:
                raise ValueError("T5 hit/noise spec missing fact_text")
            r_seg = assembler.render_recall(kw, [RecallItem(entry_id=10 + seed, timestamp="09:00:00", speaker="user", text=fact)])
            if r_seg is not None:
                segs.append(r_seg)
        segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=u1)))
        segs.append(assembler.render_think_body(t1, forced_close=False))
        segs.append(assembler.render_tool(r1))
    else:
        raise ValueError(f"Unknown task_type: {task_type!r}")

    violations = validate_trajectory(segs)
    if violations:
        raise ValueError(f"I1-I8 validation failed: {violations}")
    return segs


def call_openai_compat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    api_key: str | None = None,
    verify_ssl: bool = True,
    timeout: float = 90.0,
) -> str:
    """Call an OpenAI-compatible `/chat/completions` endpoint with `hiyo-gpt/` blocked."""
    import httpx

    validated_model = validate_model_id(model)
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": validated_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.85,
        "max_tokens": 2200,
    }
    if validated_model.startswith("ali/"):
        payload["reasoning_effort"] = "none"

    resolved_key = api_key if api_key is not None else os.environ.get("MAGPIE_API_KEY")
    headers: dict[str, str] = {}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    resp = httpx.post(url, json=payload, headers=headers or None, verify=verify_ssl, timeout=timeout)
    if resp.status_code >= 400 and is_quota_error(resp.status_code, resp.text):
        raise QuotaExhaustedError(f"Quota/rate-limit error ({resp.status_code}): {resp.text[:300]}")
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict) and data.get("error"):
        err_str = str(data["error"])
        if is_quota_error(resp.status_code, err_str):
            raise QuotaExhaustedError(f"Quota error in payload: {err_str[:300]}")
        raise RuntimeError(f"API error: {err_str[:300]}")
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    if not content.strip():
        raise ValueError(f"Empty content returned by model {validated_model}")
    return str(content)
