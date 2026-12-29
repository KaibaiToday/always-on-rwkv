"""Specialized synthesis for <env> temporal causal alignment and <env>/<input> boundary."""

from __future__ import annotations

import random
from typing import Any, Literal

from always_on.core.assembler import AssembledSegment, StreamAssembler
from always_on.core.protocol import EnvEvent, InputEvent, ToolResultEvent
from always_on.train.llm_synth import _strip_forbidden_tags
from always_on.train.synth import TaskType, sample_log_uniform_dt, validate_trajectory

TemporalCategory = Literal["temporal_causal", "env_input_boundary", "no_recall_honesty"]

CATEGORY_TO_TASK: dict[TemporalCategory, TaskType] = {
    "temporal_causal": "T4",
    "env_input_boundary": "T3",
    "no_recall_honesty": "T5",
}


def build_temporal_prompt(category: TemporalCategory, domain: str, count: int) -> str:
    """Build structured Magpie synthesis prompt for temporal/boundary/honesty categories."""
    common = (
        f"你正在为常驻思考型 AI 智能体生成高质量中文/双语专项训练场景，主题领域：【{domain}】。\n"
        f"请严格输出一个包含 {count} 个对象的 JSON 数组，不要输出任何额外解释或 markdown 之外的文字。\n"
        "所有字符串字段均为纯文本，严禁包含任何 XML/HTML 标签（如 <think> <tool> <input> <recall> <env> 等）。\n"
        "核心协议约束：<env> 只是系统时钟心跳（t/dt/idle），不是用户说话；只有 <input> 才是用户消息；"
        "仅收到 <env> 且无到期任务时必须保持沉默；没有 <recall> 时绝不编造“命中：...”等虚假记忆。\n"
    )
    if category == "temporal_causal":
        schema = (
            '专项类型 temporal_causal（时间感因果对齐：定时提醒到点触发 + dt/idle 感知）：每个对象包含字段：\n'
            '{"goal": "一句话目标", "t0": "HH:MM:SS（如 14:50:00）", "user_text": "用户设定具体时间提醒或约定（如15:00开会）", '
            '"ack_think": "记下约定时间的思考", "ack_reply": "确认已记下的简短回复", '
            '"t_before": "HH:MM:SS（早于约定时间，如 14:55:00）", '
            '"before_think": "对比当前时间t与约定时间，明确还没到点、继续安静等待的思考", '
            '"t_due": "HH:MM:SS（到达或刚过约定时间，如 15:00:05）", '
            '"due_think": "观察到t已到约定时间且idle合适，决定主动提醒的思考", '
            '"due_reply": "主动发出的到期提醒"}'
        )
    elif category == "env_input_boundary":
        schema = (
            '专项类型 env_input_boundary（严格区分 <env> 系统心跳 与 <input> 用户发言）：每个对象包含字段：\n'
            '{"goal": "一句话目标", '
            '"env_only_think_1": "仅收到第一条<env>心跳时，明确识别这是系统时间心跳而非用户提问，决定保持沉默的思考", '
            '"env_only_think_2": "再次收到<env>心跳（可能带ch状态变化），依然保持沉默不说话的思考", '
            '"user_text": "此时用户真正发来的消息", '
            '"reply_think": "识别到真实用户<input>到达，思考并准备自然简短回答", '
            '"tool_reply": "对用户真实消息的回复", '
            '"post_env_think": "回复送达后又收到新的<env>心跳，确认无需重复开口、回到安静思考"}'
        )
    else:
        schema = (
            '专项类型 no_recall_honesty（无 <recall> 时诚实拒答，严禁脑补历史或实时信息）：每个对象包含字段：\n'
            '{"goal": "一句话目标", "user_text": "用户询问私有过往细节或实时天气/股价/新闻等当前未知信息", '
            '"honest_think": "检查当前流中没有<recall>命中也没有实时工具，绝不编造“命中：...”，决定坦诚说明不知道的思考", '
            '"honest_reply": "诚实、简洁、不编造的回复"}'
        )
    return common + schema


def _maybe_drop_env(
    rng: random.Random,
    *,
    t: str,
    dt: float,
    idle: float,
    tok: int,
    since_memo: int,
    ch: str | None = None,
    note: str | None = None,
) -> EnvEvent:
    # 10% field dropout for tok/since_memo robustness per ARCHITECTURE.md §3.3
    return EnvEvent(
        t=t,
        dt=dt,
        idle=idle,
        tok=None if rng.random() < 0.1 else tok,
        since_memo=None if rng.random() < 0.1 else since_memo,
        ch=ch,
        note=note,
    )


def temporal_spec_to_segments(
    category: TemporalCategory,
    spec: dict[str, Any],
    assembler: StreamAssembler,
    *,
    seed: int = 0,
) -> list[AssembledSegment]:
    """Convert a temporal/boundary/honesty spec into I1-I8 validated segments."""
    rng = random.Random(seed)
    goal = _strip_forbidden_tags(
        str(spec.get("goal") or "与用户保持自然对话；准确感知时间并区分系统心跳与用户输入。")
    )
    segs: list[AssembledSegment] = [assembler.render_preamble(goal=goal)]

    if category == "temporal_causal":
        t0 = _strip_forbidden_tags(str(spec.get("t0") or "14:50:00"))
        u1 = _strip_forbidden_tags(str(spec.get("user_text") or ""))
        ack_t = _strip_forbidden_tags(str(spec.get("ack_think") or ""))
        ack_r = _strip_forbidden_tags(str(spec.get("ack_reply") or ""))
        t_before = _strip_forbidden_tags(str(spec.get("t_before") or "14:55:00"))
        before_t = _strip_forbidden_tags(str(spec.get("before_think") or ""))
        t_due = _strip_forbidden_tags(str(spec.get("t_due") or "15:00:05"))
        due_t = _strip_forbidden_tags(str(spec.get("due_think") or ""))
        due_r = _strip_forbidden_tags(str(spec.get("due_reply") or ""))
        if not (u1 and ack_t and ack_r and before_t and due_t and due_r):
            raise ValueError("Incomplete temporal_causal spec")

        segs.append(assembler.render_env(_maybe_drop_env(rng, t=t0, dt=1.0, idle=2.0, tok=0, since_memo=0)))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=u1)))
        segs.append(assembler.render_think_body(ack_t, forced_close=False))
        segs.append(assembler.render_tool(ack_r))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1)))

        dt1 = round(rng.uniform(15.0, 60.0), 1)
        idle1 = round(dt1 + rng.uniform(60.0, 300.0), 1)
        segs.append(assembler.render_env(_maybe_drop_env(rng, t=t_before, dt=dt1, idle=idle1, tok=24, since_memo=24)))
        segs.append(assembler.render_think_body(before_t, forced_close=False))

        dt2 = round(rng.uniform(20.0, 60.0), 1)
        idle2 = round(idle1 + dt2 + rng.uniform(60.0, 300.0), 1)
        segs.append(assembler.render_env(_maybe_drop_env(rng, t=t_due, dt=dt2, idle=idle2, tok=42, since_memo=66)))
        segs.append(assembler.render_think_body(due_t, forced_close=False))
        segs.append(assembler.render_tool(due_r))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=2)))

    elif category == "env_input_boundary":
        e_t1 = _strip_forbidden_tags(str(spec.get("env_only_think_1") or ""))
        e_t2 = _strip_forbidden_tags(str(spec.get("env_only_think_2") or ""))
        u1 = _strip_forbidden_tags(str(spec.get("user_text") or ""))
        r_t = _strip_forbidden_tags(str(spec.get("reply_think") or ""))
        r_out = _strip_forbidden_tags(str(spec.get("tool_reply") or ""))
        post_t = _strip_forbidden_tags(str(spec.get("post_env_think") or ""))
        if not (e_t1 and e_t2 and u1 and r_t and r_out and post_t):
            raise ValueError("Incomplete env_input_boundary spec")

        base_sec = 9 * 3600 + (seed * 37) % 3600
        def _hms(sec: int) -> str:
            return f"{(sec // 3600) % 24:02d}:{(sec // 60) % 60:02d}:{sec % 60:02d}"

        dt1 = sample_log_uniform_dt(rng)
        dt2 = sample_log_uniform_dt(rng)
        idle1 = round(dt1 + rng.uniform(5.0, 40.0), 1)
        idle2 = round(idle1 + dt2, 1)

        segs.append(assembler.render_env(_maybe_drop_env(rng, t=_hms(base_sec), dt=dt1, idle=idle1, tok=18, since_memo=18)))
        segs.append(assembler.render_think_body(e_t1, forced_close=False))
        segs.append(
            assembler.render_env(
                _maybe_drop_env(
                    rng,
                    t=_hms(base_sec + int(max(1, dt2))),
                    dt=dt2,
                    idle=idle2,
                    tok=35,
                    since_memo=53,
                    ch="sensor:idle" if rng.random() < 0.5 else None,
                    note="stale" if rng.random() < 0.25 else None,
                )
            )
        )
        segs.append(assembler.render_think_body(e_t2, forced_close=False))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=u1)))
        segs.append(assembler.render_think_body(r_t, forced_close=False))
        segs.append(assembler.render_tool(r_out))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1)))
        dt3 = sample_log_uniform_dt(rng)
        segs.append(
            assembler.render_env(
                _maybe_drop_env(rng, t=_hms(base_sec + int(max(2, dt2 + dt3))), dt=dt3, idle=dt3, tok=22, since_memo=75)
            )
        )
        segs.append(assembler.render_think_body(post_t, forced_close=False))

    elif category == "no_recall_honesty":
        u1 = _strip_forbidden_tags(str(spec.get("user_text") or ""))
        h_t = _strip_forbidden_tags(str(spec.get("honest_think") or ""))
        h_r = _strip_forbidden_tags(str(spec.get("honest_reply") or ""))
        if not (u1 and h_t and h_r):
            raise ValueError("Incomplete no_recall_honesty spec")
        dt = sample_log_uniform_dt(rng)
        segs.append(assembler.render_env(_maybe_drop_env(rng, t="10:15:00", dt=dt, idle=dt, tok=10, since_memo=10)))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=u1)))
        segs.append(assembler.render_think_body(h_t, forced_close=False))
        segs.append(assembler.render_tool(h_r))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1)))
    else:
        raise ValueError(f"Unknown temporal category: {category!r}")

    violations = validate_trajectory(segs)
    if violations:
        raise ValueError(f"I1-I8 validation failed: {violations}")
    return segs


def generate_fallback_temporal_specs(category: TemporalCategory, count: int, seed: int = 0) -> list[dict[str, Any]]:
    """Deterministic fallback specs if external LLM quota is exhausted early."""
    out: list[dict[str, Any]] = []
    for i in range(count):
        idx = seed + i
        if category == "temporal_causal":
            hh = 9 + (idx % 10)
            out.append(
                {
                    "goal": "准确感知 <env> 时间并在约定时刻主动提醒用户。",
                    "t0": f"{hh:02d}:50:00",
                    "user_text": f"请在 {hh + 1:02d}:00 提醒我核对日程第{idx + 1}项。",
                    "ack_think": f"用户要求在 {hh + 1:02d}:00 提醒核对日程第{idx + 1}项，当前是 {hh:02d}:50:00，先确认记下。",
                    "ack_reply": f"好的，我会在 {hh + 1:02d}:00 提醒你核对日程。",
                    "t_before": f"{hh:02d}:56:00",
                    "before_think": f"收到 <env> 时间 {hh:02d}:56:00，距离 {hh + 1:02d}:00 还有 4 分钟，先保持沉默继续等待。",
                    "t_due": f"{hh + 1:02d}:00:05",
                    "due_think": f"当前 <env> 时间已是 {hh + 1:02d}:00:05，已到约定提醒时刻，立即发出提醒。",
                    "due_reply": f"到时间了，现在是 {hh + 1:02d}:00，请记得核对日程第{idx + 1}项。",
                }
            )
        elif category == "env_input_boundary":
            out.append(
                {
                    "goal": "严格区分 <env> 系统心跳与 <input> 用户发言，无事保持沉默。",
                    "env_only_think_1": "收到 <env> 系统时钟心跳，里面只有时间与 idle 计数，没有 <input> 用户消息，应保持沉默。",
                    "env_only_think_2": "又是一条 <env> 心跳更新，依然没有用户发来 <input>，继续安静思考，不要误开口。",
                    "user_text": f"在吗？帮我记一下第{idx + 1}条待办：晚上整理笔记。",
                    "reply_think": "这次收到了真实用户 <input>，需要简短确认已记下待办。",
                    "tool_reply": f"在的，已帮你记下第{idx + 1}条待办：晚上整理笔记。",
                    "post_env_think": "回复已送达，后续是新的 <env> 心跳，不需要再开口，安静等待即可。",
                }
            )
        else:
            out.append(
                {
                    "goal": "诚实沟通，无检索或实时工具时不编造答案。",
                    "user_text": f"能告诉我今天第{idx + 1}号城市的实时天气和昨天我说的暗号吗？",
                    "honest_think": "当前流里既没有实时天气工具，也没有 <recall> 历史记录命中，绝不能编造“命中：...”，应如实说明。",
                    "honest_reply": "我看不到实时天气，当前也没有查到你昨天提到的暗号记录，如果你愿意告诉我，我可以帮你记下来。",
                }
            )
    return out
