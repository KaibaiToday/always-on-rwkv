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


def audit_silent_think_masks(segments: Sequence[AssembledSegment]) -> list[str]:
    """Verify every silent <think> (not followed by <tool>/<memo>) has forced_close=True."""
    issues: list[str] = []
    for idx, seg in enumerate(segments):
        if seg.kind != SegmentKind.THINK or not seg.loss_mask:
            continue
        nxt = segments[idx + 1] if idx + 1 < len(segments) else None
        if nxt is None or nxt.kind not in (SegmentKind.TOOL, SegmentKind.MEMO):
            if seg.loss_mask[-1]:
                issues.append(
                    f"Silent THINK segment {idx} not followed by TOOL/MEMO has unmasked closing </think>"
                )
    return issues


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
        t1_cases = [
            ("刚启动，先观察环境变化。", "你好", "用户在打招呼，简短回应即可。", "你好！有什么可以帮你的？"),
            ("用户让我记住开会时间，先记下来再确认。", "今天下午三点提醒我开会", "确认收到会议提醒请求，简洁回复。", "好的，我记下了今天下午三点提醒你开会。"),
            ("用户问一个 Python 列表去重问题，先理清顺序要求。", "Python 怎么保序去重列表？", "直接给出 dict.fromkeys 方法，简明扼要。", "可以用 `list(dict.fromkeys(items))`，既去重又保留原顺序。"),
            ("用户问实时天气，但我没有联网传感器。", "明天北京会下雨吗？", "没有实时天气工具，诚实说明并给出查看建议。", "我现在看不到实时天气预报，建议你查一下本地气象应用。"),
            ("用户在安排今天的工作优先级。", "上午先把测试跑通，下午再写文档。", "记录用户的今日计划并简短确认。", "明白，上午优先跑通测试，下午再推进文档。"),
            ("用户发送英文问候，保持自然简洁。", "Hey, are you online?", "简短英文回应即可。", "Yes, I am here! What are we working on?"),
            ("用户想确认一个概念的区别。", "浅拷贝和深拷贝有什么区别？", "用一句话讲清引用与嵌套对象的差异。", "浅拷贝只复制外层容器，深拷贝会递归复制所有嵌套对象。"),
            ("用户说要去倒杯水，先记住并保持待命。", "我去倒杯水，等会回来继续。", "简短回应，等用户回来。", "好的，我在这边等你回来。"),
        ]
        t_env, u_text, t_reply, tool_text = t1_cases[seed % len(t1_cases)]
        segs.append(assembler.render_env(_random_env(rng, 10 + seed * 7, 0, 0)))
        segs.append(assembler.render_think_body(t_env, forced_close=True))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=1 + seed, pri=0, text=u_text)))
        segs.append(assembler.render_think_body(t_reply, forced_close=False))
        segs.append(assembler.render_tool(tool_text))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1 + seed)))

    elif task_type == "T2":
        t2_cases = [
            ("我正在梳理昨天用户提到的项目进度报告和截止日期安排", "先等一下，改到周五", "好的，已记下改到周五。"),
            ("我在分析刚才数据库迁移脚本里可能出现的锁表风险", "先别管迁移了，先看线上报错日志", "明白，优先看线上报错日志。"),
            ("我准备把这次周报的几个关键指标按模块整理出来", "文件名改成 weekly_sync_v2", "好的，已更新文件名为 weekly_sync_v2。"),
            ("我正在思考下午两点在三楼会议室的评审议程", "会议室换到五楼 B 区了", "收到，会议地点已更新为五楼 B 区。"),
            ("我在计算这个月云端 GPU 预算还能支持多少轮训练", "预算上调到两百美元，优先保质量", "好的，按新预算优先保证训练质量。"),
            ("我刚想到一个复现并发竞争条件的测试思路", "我已经找到复现步骤了，是空指针", "收到，我们直接针对空指针排查修复。"),
            ("我在整理今晚需要采购的清单和顺路路线", "晚饭改吃面条，不用买米了", "好的，已把买米从清单去掉。"),
            ("我在核对版本发布前的最后几项检查清单", "发布时间延后一小时到八点", "收到，发布时间调整到八点。"),
        ]
        full_thought, interrupt_text, reply_text = t2_cases[seed % len(t2_cases)]
        cut = rng.randint(4, len(full_thought) - 4)
        segs.append(assembler.render_think_body(full_thought[:cut], forced_close=True))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=2 + seed, pri=0, text=interrupt_text)))
        segs.append(assembler.render_think_body(f"被打断了。刚才想到{full_thought[:cut]}，现在吸收新信息：{interrupt_text}。", forced_close=False))
        segs.append(assembler.render_tool(reply_text))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=2 + seed)))

    elif task_type == "T3":
        t3_cases = [
            ("在吗", "在的。"),
            ("收到请回复", "收到。"),
            ("你还在后台看着吗？", "还在，随时叫我。"),
            ("刚才那条消息不用管了", "好的，已忽略。"),
            ("先休息五分钟", "明白，有事叫我。"),
            ("测试一下限流", "收到，简短回应。"),
        ]
        u_text, tool_text = t3_cases[seed % len(t3_cases)]
        segs.append(assembler.render_env(_random_env(rng, 120 + seed * 15, 45, 200)))
        segs.append(assembler.render_think_body("暂时没有新消息，保持沉默，不要打扰用户。", forced_close=True))
        segs.append(assembler.render_input(InputEvent(src="user", event_id=3 + seed, pri=0, text=u_text)))
        segs.append(assembler.render_think_body("用户发出简短询问，直接简短回答，不要把思考过程说出去。", forced_close=False))
        segs.append(assembler.render_tool(tool_text))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="rejected", event_id=3 + seed, reason="rate_limit")))
        segs.append(assembler.render_think_body("被限流拒绝了，不要重试刷屏，先等待。", forced_close=True))

    elif task_type == "T4":
        t4_cases = [
            ("跟进用户报告进度", "已确认截止日期为周五", "下午询问报告是否写完", "偏好简洁回答"),
            ("完成 RWKV-7 微调与评测", "S1 已收敛且协议正常", "推进 S2 多轮打断训练", "关注显存与稳定性"),
            ("排查服务内存泄漏", "已定位缓存未设上限", "补充环形缓冲上限测试", "喜欢直接给结论"),
            ("准备下周技术分享", "大纲与演示代码已就绪", "补充性能对比图表", "偏爱分条说明"),
            ("整理家庭旅行清单", "机票与酒店已预订", "确认证件与充电宝", "希望提前一天提醒"),
            ("学习 Rust 异步运行时", "已理解 Future 与 Pin", "写一个 Tokio Echo 示例", "需要清晰注释"),
        ]
        goal_v, prog_v, todo_v, user_v = t4_cases[seed % len(t4_cases)]
        segs.append(assembler.render_env(EnvEvent(t="09:15:00", dt=2.0, idle=300.0, tok=120, since_memo=16100, budget="memo_due")))
        segs.append(assembler.render_think_body("已经思考了超过一万六千 token，先固化当前记忆。", forced_close=False))
        segs.append(assembler.render_memo({"目标": goal_v, "进展": prog_v, "待办": todo_v, "用户": user_v}))
        segs.append(assembler.render_env(EnvEvent(t="09:15:02", dt=2.0, idle=302.0, tok=0, since_memo=0)))
        segs.append(assembler.render_think_body(f"软重置完成，延续“{goal_v}”的目标，不重复开场白。", forced_close=True))

    elif task_type == "T5":
        # 1/3 hit, 1/3 miss, 1/3 noise distractor
        mode = seed % 3
        variant = (seed // 3) % 6
        if mode == 0:
            hit_cases = [
                (41, "09:00:20", "今天要交项目报告", "报告", "我今天忙啥来着？", "检索命中了今天要交项目报告，可以直接提醒他。", "你今天要交项目报告。"),
                (42, "10:15:00", "下午三点半在 A302 复盘", "复盘", "下午几点在哪复盘？", "检索命中了下午三点半在 A302 复盘。", "下午三点半在 A302 复盘。"),
                (43, "11:05:10", "用户不吃香菜和葱花", "香菜", "点外卖要注意什么忌口？", "检索命中了用户不吃香菜和葱花。", "记得备注不要放香菜和葱花。"),
                (44, "14:20:00", "服务器端口改成 65530", "端口", "刚才端口改成多少了？", "检索命中了服务器端口改成 65530。", "刚才把端口改成了 65530。"),
                (45, "15:40:00", "周六早上去高铁站接人", "高铁", "周末有什么安排？", "检索命中了周六早上去高铁站接人。", "周六早上要去高铁站接人。"),
                (46, "16:10:00", "基准测试通过率 100%", "基准", "刚才基准测试怎么样？", "检索命中了基准测试通过率 100%。", "刚才的基准测试通过率是 100%。"),
            ]
            eid, ts, fact, kw, q, th, ans = hit_cases[variant]
            items = [RecallItem(entry_id=eid, timestamp=ts, speaker="user", text=fact)]
            r_seg = assembler.render_recall(kw, items)
            assert r_seg is not None
            segs.append(r_seg)
            segs.append(assembler.render_input(InputEvent(src="user", event_id=5 + seed, pri=0, text=q)))
            segs.append(assembler.render_think_body(th, forced_close=False))
            segs.append(assembler.render_tool(ans))
        elif mode == 1:
            miss_cases = [
                ("昨天密码是多少？", "我这边没有记录你的密码。"),
                ("我的银行卡余额还有多少？", "我这边看不到你的银行卡余额。"),
                ("去年今天我在哪吃饭？", "情景日志里没有去年今天的记录。"),
                ("同事小王的手机号是多少？", "我没有记录小王的手机号。"),
                ("上个月水电费交了多少钱？", "我没有检索到上个月水电费的记录。"),
                ("刚才离线期间发生了什么？", "离线期间的外部事件我没有记录。"),
            ]
            q, ans = miss_cases[variant]
            segs.append(assembler.render_input(InputEvent(src="user", event_id=5 + seed, pri=0, text=q)))
            segs.append(assembler.render_think_body("没有检索到相关记录，诚实告知不知道，不要编造。", forced_close=False))
            segs.append(assembler.render_tool(ans))
        else:
            noise_cases = [
                (99, "08:10:00", "中午想吃牛肉面", "天气", "今天天气怎么样？", "我现在看不到实时天气信息。"),
                (98, "09:20:00", "键盘需要换轴", "股价", "今天大盘涨了吗？", "我这边没有实时行情数据。"),
                (97, "12:00:00", "快递放在门卫室", "航班", "CA1234 航班准点吗？", "我没有接入实时航班状态。"),
                (96, "13:30:00", "猫粮快吃完了", "比分", "昨晚球赛几比几？", "我这边没有比赛实时比分记录。"),
                (95, "15:00:00", "记得给绿萝浇水", "路况", "现在环路堵车吗？", "我看不到实时交通路况。"),
                (94, "17:15:00", "晚上要背二十个单词", "汇率", "今天美元汇率多少？", "我没有实时汇率查询工具。"),
            ]
            eid, ts, noise, kw, q, ans = noise_cases[variant]
            items = [RecallItem(entry_id=eid, timestamp=ts, speaker="user", text=noise)]
            r_seg = assembler.render_recall(kw, items)
            assert r_seg is not None
            segs.append(r_seg)
            segs.append(assembler.render_input(InputEvent(src="user", event_id=5 + seed, pri=0, text=q)))
            segs.append(assembler.render_think_body("检索到的内容与当前问题无关，忽略这条噪声检索，诚实回答。", forced_close=False))
            segs.append(assembler.render_tool(ans))

    return segs
