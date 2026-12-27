"""Seeded deterministic trajectory synthesis (T1-T5) and I1-I8 validator (§10.2)."""

from __future__ import annotations

import math
import random
from typing import Literal, Sequence

from always_on.core.assembler import AssembledSegment, StreamAssembler
from always_on.core.protocol import (
    FORBIDDEN_PHRASES,
    EnvEvent,
    InputEvent,
    RecallItem,
    SegmentKind,
    ToolResultEvent,
)

TaskType = Literal["T1", "T2", "T3", "T4", "T5"]


def sample_log_uniform_dt(rng: random.Random, low: float = 0.2, high: float = 60.0) -> float:
    """Sample dt/idle log-uniformly in [low, high] seconds (§3.3)."""
    u = rng.uniform(math.log(low), math.log(high))
    return round(math.exp(u), 2)


def validate_trajectory(segments: Sequence[AssembledSegment]) -> list[str]:
    """Validate protocol invariants I1-I8 across an assembled segment sequence."""
    violations: list[str] = []
    if not segments or segments[0].kind != SegmentKind.PREAMBLE:
        violations.append("Missing leading PREAMBLE segment")

    for idx, seg in enumerate(segments):
        # I3: orchestrator-only segments must be strictly loss-masked
        if seg.kind in (
            SegmentKind.PREAMBLE,
            SegmentKind.ENV,
            SegmentKind.INPUT,
            SegmentKind.RECALL,
            SegmentKind.TOOL_RESULT,
            SegmentKind.ABORT,
        ):
            if any(seg.loss_mask):
                violations.append(f"I3 violation: segment {idx} ({seg.kind}) has unmasked loss")

        # I3 / I4: model-generated segments must not contain orchestrator-only prefixes
        if seg.kind in (SegmentKind.THINK, SegmentKind.TOOL, SegmentKind.MEMO):
            for phrase in FORBIDDEN_PHRASES:
                if phrase in seg.text:
                    violations.append(f"I3 violation: model segment {idx} contains {phrase!r}")

        # I7: <tool> must be plain text, no JSON object wrapper and no nested <tool>
        if seg.kind == SegmentKind.TOOL:
            inner = seg.text.removeprefix("<tool>").removesuffix("</tool>").strip()
            if "<tool" in inner:
                violations.append(f"I1/I7 violation: nested <tool in segment {idx}")
            if inner.startswith("{") and inner.endswith("}") and ('"name"' in inner or '"args"' in inner):
                violations.append(f"I7 violation: JSON tool call found in segment {idx}")

        # I8: <recall> must include ids="..." attribute and verbatim [#id ...] lines
        if seg.kind == SegmentKind.RECALL:
            if 'ids="' not in seg.text or "[#" not in seg.text:
                violations.append(f"I8 violation: recall segment {idx} missing ids or verbatim prefix")

    return violations


def _random_env(rng: random.Random, t_sec: int, tok: int, since_memo: int) -> EnvEvent:
    dt = sample_log_uniform_dt(rng)
    idle = sample_log_uniform_dt(rng)
    # 10% probability of dropping optional fields (§3.3)
    drop = rng.random() < 0.10
    hh = (9 + (t_sec // 3600)) % 24
    mm = (t_sec // 60) % 60
    ss = t_sec % 60
    t_str = f"{hh:02d}:{mm:02d}" if drop else f"{hh:02d}:{mm:02d}:{ss:02d}"
    return EnvEvent(
        t=t_str,
        dt=None if drop else dt,
        idle=idle,
        tok=tok,
        since_memo=since_memo,
        ch="noise:42dB↑" if rng.random() < 0.20 else None,
        budget="memo_due" if rng.random() < 0.10 else None,
        note="stale" if rng.random() < 0.10 else None,
    )


def synthesize_trajectory(
    task_type: TaskType,
    assembler: StreamAssembler,
    *,
    seed: int = 0,
) -> list[AssembledSegment]:
    """Generate a deterministic, validated training trajectory for T1..T5."""
    rng = random.Random(seed)
    segs: list[AssembledSegment] = [
        assembler.render_preamble(goal="与用户保持自然对话；记住他关心的事；空闲时整理思路。")
    ]

    if task_type == "T1":
        segs.append(assembler.render_env(_random_env(rng, 10, 0, 0)))
        segs.append(assembler.render_think_body("刚启动，先观察环境变化。", forced_close=False))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text="你好")))
        segs.append(assembler.render_think_body("用户在打招呼，简短回应即可。", forced_close=False))
        segs.append(assembler.render_tool("你好！有什么可以帮你的？"))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1)))

    elif task_type == "T2":
        # Random mid-sentence preemption cut point
        full_thought = "我正在梳理昨天用户提到的项目进度报告和截止日期安排"
        cut = rng.randint(4, len(full_thought) - 4)
        segs.append(assembler.render_think_body(full_thought[:cut], forced_close=True))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=2, pri=0, text="先等一下，改到周五")))
        segs.append(assembler.render_think_body(f"被打断了。刚才想到{full_thought[:cut]}，现在吸收新信息：改到周五。", forced_close=False))
        segs.append(assembler.render_tool("好的，已记下改到周五。"))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=2)))

    elif task_type == "T3":
        # Output decision: stay silent when idle, respect rate-limit rejection without spamming
        segs.append(assembler.render_env(_random_env(rng, 120, 45, 200)))
        segs.append(assembler.render_think_body("暂时没有新消息，保持沉默，不要打扰用户。", forced_close=False))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=3, pri=0, text="在吗")))
        segs.append(assembler.render_think_body("用户询问在不在，直接简短回答，不要把思考过程说出去。", forced_close=False))
        segs.append(assembler.render_tool("在的。"))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="rejected", event_id=3, reason="rate_limit")))
        segs.append(assembler.render_think_body("被限流拒绝了，不要重试刷屏，先等待。", forced_close=False))

    elif task_type == "T4":
        # Long-horizon consolidation + cold continuation after soft reset
        segs.append(assembler.render_env(EnvEvent(t="09:15:00", dt=2.0, idle=300.0, tok=120, since_memo=16100, budget="memo_due")))
        segs.append(assembler.render_think_body("已经思考了超过一万六千 token，先固化当前记忆。", forced_close=False))
        segs.append(
            assembler.render_memo(
                {
                    "目标": "跟进用户报告进度",
                    "进展": "已确认截止日期为周五",
                    "待办": "下午询问报告是否写完",
                    "用户": "偏好简洁回答",
                }
            )
        )
        segs.append(assembler.render_env(EnvEvent(t="09:15:02", dt=2.0, idle=302.0, tok=0, since_memo=0)))
        segs.append(assembler.render_think_body("软重置完成，延续跟进周五报告的目标，不重复开场白。", forced_close=False))

    elif task_type == "T5":
        # 1/3 hit, 1/3 miss, 1/3 noise distractor
        mode = seed % 3
        if mode == 0:
            items = [RecallItem(entry_id=41, timestamp="09:00:20", speaker="user", text="今天要交项目报告")]
            r_seg = assembler.render_recall("报告", items)
            assert r_seg is not None
            segs.append(r_seg)
            segs.append(assembler.render_input(InputEvent(src="user", event_id=5, pri=0, text="我今天忙啥来着？")))
            segs.append(assembler.render_think_body("检索命中了今天要交项目报告，可以直接提醒他。", forced_close=False))
            segs.append(assembler.render_tool("你今天要交项目报告。"))
        elif mode == 1:
            segs.append(assembler.render_input(InputEvent(src="user", event_id=5, pri=0, text="昨天密码是多少？")))
            segs.append(assembler.render_think_body("没有检索到相关记录，诚实告知不知道。", forced_close=False))
            segs.append(assembler.render_tool("我这边没有记录你的密码。"))
        else:
            items = [RecallItem(entry_id=99, timestamp="08:10:00", speaker="user", text="中午想吃牛肉面")]
            r_seg = assembler.render_recall("天气", items)
            assert r_seg is not None
            segs.append(r_seg)
            segs.append(assembler.render_input(InputEvent(src="user", event_id=5, pri=0, text="今天天气怎么样？")))
            segs.append(assembler.render_think_body("检索到的牛肉面与天气无关，忽略这条噪声检索。", forced_close=False))
            segs.append(assembler.render_tool("我现在看不到实时天气信息。"))

    return segs
