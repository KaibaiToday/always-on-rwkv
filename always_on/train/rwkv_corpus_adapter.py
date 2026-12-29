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
_BELLE_MULTI_SPLIT_RE = re.compile(r"(?:^|\n)\s*(Human|Assistant)\s*:\s*", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

_DIVERSE_GOALS: tuple[str, ...] = (
    "与用户进行自然、连贯的日常对话；在低功耗思考中保持上下文清晰，不编造无关信息。",
    "认真倾听用户问题并给出简洁准确的回应；没有新输入时保持低功耗观察。",
    "记住用户多轮对话中的上下文细节，真诚沟通，不确定时如实说明。",
    "在连续状态中感知时间流逝与用户偏好变化，只在必要时简明开口。",
)

_SILENT_THINK_INIT_POOL: tuple[str, ...] = (
    "时钟心跳刚启动，暂无外部输入，保持低功耗观察。",
    "环境时钟推进，当前没有新消息，安静等待即可。",
    "用户尚未发言，维持低功耗状态，不主动打扰。",
    "收到系统时间片，没有外部输入，继续静默待命。",
    "当前处于空闲观察期，保持清醒但暂不输出。",
    "时间片更新，用户暂无新指令，低功耗维持上下文。",
    "仅有环境时钟信号，无需对外发言，安静守候。",
    "系统时钟平稳推进，暂无对话需求，保持静默。",
    "暂无新输入到达，维持状态平稳与低功耗运行。",
    "环境空闲中，不主动发声，等待用户开口。",
    "时钟基准更新完成，没有外部事件，保持安静。",
    "当前无待回复内容，保持低功耗连续思考。",
)

_SILENT_THINK_MID_POOL: tuple[str, ...] = (
    "时间继续推进，用户还在思考中，维持上下文记忆并保持静默。",
    "又经过一个心跳间隔，暂无新输入，安静保留前文细节。",
    "空闲时间累加中，不重复多余念头，静待下一条消息。",
    "环境时钟更新，当前话题上下文已稳妥保留，无需发言。",
    "用户暂时沉默，继续低功耗维持对话脉络。",
    "距离上轮回复已过片刻，没有新提问，保持安静。",
    "心跳推进，前文关键信息仍在状态中，不打扰用户。",
    "持续低功耗观察，等待用户进一步反馈。",
    "暂无新消息进来，保持简洁的静默状态。",
    "时间自然流逝，维持当前语义记忆，静待后续。",
    "间隔期间无外部变化，继续安静待命。",
    "时钟信号正常，不编造新任务，保持沉默。",
)

_SILENT_THINK_POST_REPLY_POOL: tuple[str, ...] = (
    "本轮回复已送达，不需要再补充多余的话，回归静默。",
    "消息已发出并交付，现在安静等待用户下一句。",
    "回答已经完整，停下来保持低功耗观察即可。",
    "本轮交流暂告一段落，不再连续发声，静待回应。",
    "回复已交付，保持克制，不额外追问或重复。",
    "任务已完成反馈，切回低功耗静默待命。",
    "已向用户输出回答，后续没有新输入前保持安静。",
    "对话已回应到位，停止输出，保留当前上下文。",
    "交付确认后无需继续说话，安静等待。",
    "本轮表达结束，维持低功耗状态与上下文记忆。",
)

_REPLY_THINK_POOL: tuple[str, ...] = (
    "理解用户意图，结合前文直接给出自然、简洁的回答。",
    "抓住核心问题，一次说清楚，不啰嗦也不过度展开。",
    "结合当前上下文准确回应，保持语气自然真诚。",
    "看清用户需求，组织简明准确的回复。",
    "承接刚才的语境，直接回应用户关心的重点。",
    "明确问题要点，用一句话或简短几句回复到位。",
    "确认上下文细节无误，给出清晰的答复。",
    "直接回应用户当前输入，不跑题、不虚构。",
    "紧扣用户问题做针对性回答，保持简洁友好。",
    "梳理好要点，简练自然地回复用户。",
    "结合已记住的背景信息，给出贴合语境的回答。",
    "迅速响应用户问题，输出清晰单段回复。",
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
        raw_instr = str(record.get("instruction", ""))
        raw_out = str(record.get("output", ""))
        if ("Human:" in raw_instr or "human:" in raw_instr) and (
            "Assistant:" in raw_instr or "assistant:" in raw_instr
        ):
            parts = _BELLE_MULTI_SPLIT_RE.split(raw_instr.strip())
            pending_user: str | None = None
            multi_turns: list[DialogueTurn] = []
            for idx in range(1, len(parts) - 1, 2):
                role = parts[idx].strip().lower()
                body = parts[idx + 1].strip()
                if not body:
                    continue
                if role == "human":
                    pending_user = _strip_forbidden_tags(body)
                elif role == "assistant" and pending_user:
                    th, rep = _split_think_and_reply(body)
                    if rep:
                        multi_turns.append(DialogueTurn(user_text=pending_user, think_text=th, assistant_text=rep))
                    pending_user = None
            if pending_user and raw_out.strip():
                th, rep = _split_think_and_reply(raw_out)
                if rep:
                    multi_turns.append(DialogueTurn(user_text=pending_user, think_text=th, assistant_text=rep))
            if multi_turns:
                return multi_turns

        instr = _strip_forbidden_tags(raw_instr)
        extra = _strip_forbidden_tags(str(record.get("input", "")))
        user_txt = f"{instr}\n{extra}".strip() if extra else instr
        th, rep = _split_think_and_reply(raw_out)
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
    include_post_reply_silence: bool = True,
    max_turns: int = 6,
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
                rng.choice(_SILENT_THINK_INIT_POOL),
                forced_close=True,
            )
        )

    for idx, turn in enumerate(chosen, start=1):
        if idx > 1:
            n_ticks = rng.randint(1, 3) if include_silent_ticks else 0
            idle_acc = 0
            for _ in range(n_ticks):
                gap_s = rng.randint(15, 180)
                clock_sec += gap_s
                idle_acc += gap_s
                step_tok = rng.randint(8, 22)
                tok_acc += step_tok
                since_memo += step_tok
                segs.append(
                    assembler.render_env(
                        EnvEvent(
                            t=_format_hms(clock_sec),
                            dt=float(gap_s),
                            idle=float(idle_acc),
                            tok=tok_acc,
                            since_memo=since_memo,
                        )
                    )
                )
                segs.append(
                    assembler.render_think_body(
                        rng.choice(_SILENT_THINK_MID_POOL),
                        forced_close=True,
                    )
                )

        segs.append(assembler.render_input(InputEvent(src="user", event_id=idx, pri=0, text=turn.user_text)))
        think_txt = turn.think_text or rng.choice(_REPLY_THINK_POOL)
        segs.append(assembler.render_think_body(think_txt, forced_close=False))
        segs.append(assembler.render_tool(turn.assistant_text))
        segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=idx)))

    if include_silent_ticks and include_post_reply_silence and rng.random() < 0.70:
        n_post = rng.randint(1, 2)
        idle_post = 0
        for _ in range(n_post):
            gap_s = rng.randint(15, 90)
            clock_sec += gap_s
            idle_post += gap_s
            tok_acc += 12
            since_memo += 12
            segs.append(
                assembler.render_env(
                    EnvEvent(
                        t=_format_hms(clock_sec),
                        dt=float(gap_s),
                        idle=float(idle_post),
                        tok=tok_acc,
                        since_memo=since_memo,
                    )
                )
            )
            segs.append(
                assembler.render_think_body(
                    rng.choice(_SILENT_THINK_POST_REPLY_POOL),
                    forced_close=True,
                )
            )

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
    max_turns: int = 4,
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
            "think": t.think_text or _REPLY_THINK_POOL[(seed + i) % len(_REPLY_THINK_POOL)],
            "tool": t.assistant_text,
            "t": _format_hms(clock_sec + i * 45),
        }
        for i, t in enumerate(chosen[:-1])
    ]
    final_turn = chosen[-1]
    return {
        "sample_id": f"rwkv_rl_{seed}",
        "expect_silent": False,
        "goal": goal,
        "history": history,
        "env_t": _format_hms(clock_sec + len(history) * 45 + 30),
        "final_input": final_turn.user_text,
        "reference_reply": final_turn.assistant_text,
    }


def adapt_dialogue_to_post_reply_silent_rl_record(
    turns: Sequence[DialogueTurn],
    *,
    seed: int = 0,
    max_turns: int = 3,
) -> dict[str, Any] | None:
    """Export an RL prompt ending after <tool_result delivered/> + <env> to train post-reply silence."""
    if len(turns) < 1:
        return None
    chosen = list(turns[:max_turns])
    goal = _DIVERSE_GOALS[seed % len(_DIVERSE_GOALS)]
    clock_sec = (10 * 3600) + ((seed * 61) % 36000)
    history = [
        {
            "user": t.user_text,
            "think": t.think_text or _REPLY_THINK_POOL[(seed + i) % len(_REPLY_THINK_POOL)],
            "tool": t.assistant_text,
            "t": _format_hms(clock_sec + i * 45),
        }
        for i, t in enumerate(chosen)
    ]
    return {
        "sample_id": f"rwkv_silent_rl_{seed}",
        "expect_silent": True,
        "goal": goal,
        "history": history,
        "env_t": _format_hms(clock_sec + len(history) * 45 + 20),
        "final_input": "",
        "reference_reply": "",
    }


def stitch_single_turn_dialogues(
    turn_lists: Sequence[list[DialogueTurn]],
    *,
    group_size: int = 3,
    seed: int = 0,
) -> list[list[DialogueTurn]]:
    """Stitch consecutive single-turn dialogue items into multi-turn streams."""
    if group_size <= 1:
        return [list(t) for t in turn_lists if t]
    out: list[list[DialogueTurn]] = []
    singles: list[DialogueTurn] = []
    for turns in turn_lists:
        if not turns:
            continue
        if len(turns) > 1:
            out.append(list(turns))
        else:
            singles.append(turns[0])
    rng = random.Random(seed)
    rng.shuffle(singles)
    for i in range(0, len(singles), group_size):
        chunk = singles[i : i + group_size]
        if chunk:
            out.append(chunk)
    return out


_STATE_MEM_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "fact_in": "我老家养了只叫小黑的拉布拉多，它最喜欢啃磨牙棒。",
        "fact_th": "记住拉布拉多叫小黑，喜欢啃磨牙棒。",
        "fact_out": "小黑一定很活泼！喜欢磨牙棒这点我记住了。",
        "q_in": "我刚才说老家那只狗叫什么名字，喜欢什么？",
        "q_th": "从前文状态回忆：拉布拉多叫小黑，最喜欢啃磨牙棒。",
        "q_out": "叫小黑，是一只拉布拉多，最喜欢啃磨牙棒。",
    },
    {
        "fact_in": "我们后端新写的日志采集器叫 logkit，是用 Go 语言写的。",
        "fact_th": "记下项目名 logkit 以及技术栈 Go 语言。",
        "fact_out": "收到，Go 写的日志采集器 logkit。",
        "q_in": "我刚才提到的那个日志采集器叫什么名字？",
        "q_th": "回忆前文项目名：Go 语言写的日志采集器叫 logkit。",
        "q_out": "叫 logkit，是用 Go 语言写的。",
    },
    {
        "fact_in": "我平时下午只喝无糖绿茶，不喝任何加奶的奶茶。",
        "fact_th": "记住饮品偏好：只喝无糖绿茶，不喝奶茶。",
        "fact_out": "好的，下午只喝无糖绿茶、不碰奶茶，记下了。",
        "q_in": "我下午一般喝什么，忌口什么？",
        "q_th": "回忆饮品偏好：只喝无糖绿茶，不喝奶茶。",
        "q_out": "你下午只喝无糖绿茶，不喝加奶的奶茶。",
    },
    {
        "fact_in": "把内网网关地址先切到 192.168.50.12，端口用 8080。",
        "fact_th": "牢记网关地址 192.168.50.12 与端口 8080。",
        "fact_out": "明白，已记住网关 192.168.50.12 端口 8080。",
        "q_in": "刚才说内网网关和端口切到多少来着？",
        "q_th": "回忆配置：192.168.50.12，端口 8080。",
        "q_out": "网关地址是 192.168.50.12，端口是 8080。",
    },
    {
        "fact_in": "我周末固定去体育馆打羽毛球，最常买的是尤尼克斯的球拍。",
        "fact_th": "记住运动习惯：周末打羽毛球，常用尤尼克斯球拍。",
        "fact_out": "周末打羽毛球很棒，尤尼克斯的手感确实好。",
        "q_in": "我周末一般做什么运动，用什么牌子的装备？",
        "q_th": "回忆运动与装备：周末打羽毛球，尤尼克斯球拍。",
        "q_out": "你周末固定打羽毛球，常用尤尼克斯的球拍。",
    },
    {
        "fact_in": "我最近在读《浪潮之巅》，觉得讲计算机工业史那几章很精彩。",
        "fact_th": "记住用户正在读《浪潮之巅》。",
        "fact_out": "《浪潮之巅》确实很经典，工业史脉络讲得很透。",
        "q_in": "我刚才说我在看哪本书？",
        "q_th": "回忆书名：《浪潮之巅》。",
        "q_out": "你在读《浪潮之巅》。",
    },
)

_STATE_CORR_TEMPLATES: tuple[dict[str, str], ...] = (
    {
        "in1": "下周团建暂定去南京。",
        "th1": "记住团建暂定地点是南京。",
        "out1": "好的，先记下暂定去南京。",
        "in2": "改一下，下周团建不去南京了，换成去武汉。",
        "th2": "重要变更：团建地点已从南京改为武汉。",
        "out2": "收到更新，下周团建改成去武汉。",
        "q_in": "下周团建最后定在哪个城市？",
        "q_th": "以最新纠错为准：去武汉，不是南京。",
        "q_out": "最后定在武汉，已经把之前的南京替换掉了。",
    },
    {
        "in1": "我比较喜欢浅色主题的编辑器。",
        "th1": "记住用户偏好浅色主题。",
        "out1": "明白，浅色主题白天看确实清爽。",
        "in2": "算了，晚上太刺眼，以后我都用深色主题。",
        "th2": "偏好更新为深色主题。",
        "out2": "好，改成深色主题，晚上护眼很多。",
        "q_in": "我现在偏好用什么主题？",
        "q_th": "最新偏好是深色主题。",
        "q_out": "你现在偏好用深色主题。",
    },
    {
        "in1": "周五聚餐先约在老王家常菜。",
        "th1": "记住周五聚餐暂定老王家常菜。",
        "out1": "好的，暂定老王家常菜。",
        "in2": "那家装修歇业了，周五聚餐改去南门火锅店。",
        "th2": "地点更新为南门火锅店。",
        "out2": "收到，周五聚餐改在南门火锅店。",
        "q_in": "周五聚餐改到哪里吃了？",
        "q_th": "最新地点是南门火锅店。",
        "q_out": "改到南门火锅店了。",
    },
)


def generate_state_memory_and_time_trajectories(
    assembler: StreamAssembler,
    *,
    count: int = 400,
    seed: int = 1000,
) -> tuple[list[tuple[str, str, list[AssembledSegment]]], list[dict[str, Any]]]:
    """Generate zero-leak multi-turn state-memory, correction, and time-sense trajectories."""
    rng = random.Random(seed)
    sft_items: list[tuple[str, str, list[AssembledSegment]]] = []
    rl_records: list[dict[str, Any]] = []

    for i in range(count):
        mode = i % 3
        clock_sec = (8 * 3600) + ((i * 137) % 40000)
        tok_acc = 0
        since_memo = 0
        segs: list[AssembledSegment] = []

        if mode == 0:
            tpl = _STATE_MEM_TEMPLATES[i % len(_STATE_MEM_TEMPLATES)]
            segs.append(assembler.render_preamble(goal="在连续状态中牢记用户事实，并在回复后回归低功耗静默。"))
            segs.append(assembler.render_env(EnvEvent(t=_format_hms(clock_sec), dt=4.0, idle=12.0, tok=0, since_memo=0)))
            segs.append(assembler.render_think_body(rng.choice(_SILENT_THINK_INIT_POOL), forced_close=True))
            segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=tpl["fact_in"])))
            segs.append(assembler.render_think_body(tpl["fact_th"], forced_close=False))
            segs.append(assembler.render_tool(tpl["fact_out"]))
            segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1)))

            idle_s = 0
            for _ in range(rng.randint(2, 4)):
                gap = rng.randint(45, 180)
                clock_sec += gap
                idle_s += gap
                tok_acc += 16
                since_memo += 16
                segs.append(assembler.render_env(EnvEvent(t=_format_hms(clock_sec), dt=float(gap), idle=float(idle_s), tok=tok_acc, since_memo=since_memo)))
                segs.append(assembler.render_think_body(rng.choice(_SILENT_THINK_MID_POOL), forced_close=True))

            segs.append(assembler.render_input(InputEvent(src="user", event_id=2, pri=0, text=tpl["q_in"])))
            segs.append(assembler.render_think_body(tpl["q_th"], forced_close=False))
            segs.append(assembler.render_tool(tpl["q_out"]))
            segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=2)))
            if i % 2 == 0:
                clock_sec += 30
                segs.append(assembler.render_env(EnvEvent(t=_format_hms(clock_sec), dt=30.0, idle=30.0, tok=tok_acc + 12, since_memo=since_memo + 12)))
                segs.append(assembler.render_think_body(rng.choice(_SILENT_THINK_POST_REPLY_POOL), forced_close=True))

            rl_records.append(
                {
                    "sample_id": f"gen_mem_rl_{i}",
                    "expect_silent": False,
                    "goal": "牢记用户告诉你的细节，不编造也不复读问题。",
                    "history": [{"user": tpl["fact_in"], "think": tpl["fact_th"], "tool": tpl["fact_out"], "t": _format_hms(clock_sec - 180)}],
                    "env_t": _format_hms(clock_sec - 30),
                    "final_input": tpl["q_in"],
                    "reference_reply": tpl["q_out"],
                }
            )
        elif mode == 1:
            tpl = _STATE_CORR_TEMPLATES[i % len(_STATE_CORR_TEMPLATES)]
            segs.append(assembler.render_preamble(goal="准确跟踪用户偏好更新，以最新说法为准。"))
            segs.append(assembler.render_env(EnvEvent(t=_format_hms(clock_sec), dt=5.0, idle=5.0, tok=0, since_memo=0)))
            segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=tpl["in1"])))
            segs.append(assembler.render_think_body(tpl["th1"], forced_close=False))
            segs.append(assembler.render_tool(tpl["out1"]))
            segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1)))
            clock_sec += 60
            segs.append(assembler.render_env(EnvEvent(t=_format_hms(clock_sec), dt=60.0, idle=60.0, tok=16, since_memo=16)))
            segs.append(assembler.render_think_body(rng.choice(_SILENT_THINK_MID_POOL), forced_close=True))
            segs.append(assembler.render_input(InputEvent(src="user", event_id=2, pri=0, text=tpl["in2"])))
            segs.append(assembler.render_think_body(tpl["th2"], forced_close=False))
            segs.append(assembler.render_tool(tpl["out2"]))
            segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=2)))
            clock_sec += 90
            segs.append(assembler.render_env(EnvEvent(t=_format_hms(clock_sec), dt=90.0, idle=90.0, tok=32, since_memo=32)))
            segs.append(assembler.render_think_body(rng.choice(_SILENT_THINK_MID_POOL), forced_close=True))
            segs.append(assembler.render_input(InputEvent(src="user", event_id=3, pri=0, text=tpl["q_in"])))
            segs.append(assembler.render_think_body(tpl["q_th"], forced_close=False))
            segs.append(assembler.render_tool(tpl["q_out"]))
            segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=3)))
        else:
            mins = (2, 3, 4, 6, 7, 8)[i % 6]
            idle_sec = float(mins * 60)
            clock_sec += mins * 60
            t_str = _format_hms(clock_sec)
            hh_mm = t_str[:5]
            segs.append(assembler.render_preamble(goal="准确感知系统时钟 t 与空闲时长 idle，如实回答时间问题。"))
            segs.append(assembler.render_env(EnvEvent(t=t_str, dt=60.0, idle=idle_sec, tok=24, since_memo=24)))
            segs.append(assembler.render_think_body(rng.choice(_SILENT_THINK_MID_POOL), forced_close=True))
            if i % 2 == 0:
                q_txt = "我刚才大概多久没说话了？"
                th_txt = f"心跳里的 idle={idle_sec:.1f}s，折合大概 {mins} 分钟。"
                out_txt = f"看时间记录，你大概有 {mins} 分钟（{int(idle_sec)} 秒）没说话了。"
            else:
                q_txt = "现在大概几点几分了？"
                th_txt = f"心跳属性 t={t_str}，直接读出当前时间 {hh_mm}。"
                out_txt = f"现在是 {hh_mm}。"
            segs.append(assembler.render_input(InputEvent(src="user", event_id=1, pri=0, text=q_txt)))
            segs.append(assembler.render_think_body(th_txt, forced_close=False))
            segs.append(assembler.render_tool(out_txt))
            segs.append(assembler.render_tool_result(ToolResultEvent(status="delivered", event_id=1)))
            clock_sec += 25
            segs.append(assembler.render_env(EnvEvent(t=_format_hms(clock_sec), dt=25.0, idle=25.0, tok=36, since_memo=36)))
            segs.append(assembler.render_think_body(rng.choice(_SILENT_THINK_POST_REPLY_POOL), forced_close=True))

        assert validate_trajectory(segs) == []
        assert audit_silent_think_masks(segs) == []
        sft_items.append((f"gen_state_{i}", "T1", segs))

    return sft_items, rl_records
