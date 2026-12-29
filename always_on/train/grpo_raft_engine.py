"""S4 GRPO/DAPO + S5 RAFT closed-loop training engine (§10.3 & §11.3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Protocol, Sequence

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.train.cloud_runner import load_train_config
from always_on.train.dataset import PackedSequence, export_samples_jsonl
from always_on.train.grpo_trainer import compute_group_advantages, dapo_clipped_objective
from always_on.train.raft_loop import RaftCandidate, select_raft_round
from always_on.train.rewards import RewardOutcome
from always_on.train.synth import TaskType, synthesize_trajectory


@dataclass(frozen=True)
class GRPORaftConfig:
    """Resolved S4 GRPO + S5 RAFT hyperparameters."""

    base_model: str
    max_length: int
    kl_coef: float
    rollout_batch: int
    clip_low: float
    clip_high: float
    raft_top_fraction: float
    raft_min_reward: float
    rounds: int


@dataclass(frozen=True)
class RolloutSample:
    """Single on-policy rollout paired with policy ratio and KL divergence."""

    candidate: RaftCandidate
    policy_ratio: float = 1.0
    kl_div: float = 0.0
    penalize_tool_only: bool = False
    group_id: int = 0
    old_logprobs: tuple[float, ...] | None = None
    prompt_ids: tuple[int, ...] | None = None
    completion_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class RoundReport:
    """Per-round summary of GRPO advantage scoring and RAFT rejection sampling."""

    round_idx: int
    group_size: int
    mean_reward: float
    std_reward: float
    hard_gated_fraction: float
    dapo_objective: float
    raft_accepted: int
    raft_rejected: int
    raft_packed: int
    raft_mean_reward: float
    raft_dataset_path: str | None


class GRPORolloutBackend(Protocol):
    """Pluggable rollout + policy-update backend for zero-GPU local testing and A100 runs."""

    def sample_rollouts(self, round_idx: int, batch_size: int) -> Sequence[RolloutSample]: ...

    def apply_grpo_step(
        self,
        round_idx: int,
        advantages: Sequence[float],
        objective: float,
        samples: Sequence[RolloutSample],
    ) -> dict[str, Any]: ...

    def apply_raft_sft(
        self,
        round_idx: int,
        packed_sequences: Sequence[PackedSequence],
        output_dir: Path,
    ) -> dict[str, Any]: ...


class SyntheticGRPORolloutBackend:
    """Deterministic zero-GPU rollout backend synthesizing valid + gated T1-T5 trajectories."""

    def __init__(self) -> None:
        self._asm = StreamAssembler(Utf8ByteTokenizer())
        self.grpo_steps: list[dict[str, Any]] = []
        self.raft_steps: list[dict[str, Any]] = []

    def sample_rollouts(self, round_idx: int, batch_size: int) -> list[RolloutSample]:
        tasks: tuple[TaskType, ...] = ("T1", "T2", "T3", "T4", "T5")
        out: list[RolloutSample] = []
        for idx in range(batch_size):
            task = tasks[idx % len(tasks)]
            seed = round_idx * 100 + idx
            segs = synthesize_trajectory(task, self._asm, seed=seed)
            if idx % 4 == 3:
                outcome = RewardOutcome(tags_valid=False, checklist_score=0.0)
                ratio = 1.15
                kl = 0.04
            elif idx % 2 == 0:
                outcome = RewardOutcome(
                    tags_valid=True,
                    checklist_score=0.95,
                    timely_reply=True,
                    silence_correct=True,
                    recall_used_correctly=True,
                )
                ratio = 1.05
                kl = 0.01
            else:
                outcome = RewardOutcome(
                    tags_valid=True,
                    checklist_score=0.65,
                    timely_reply=True,
                    premature_interrupts=1,
                    think_leak_rate=0.05,
                )
                ratio = 0.96
                kl = 0.02

            out.append(
                RolloutSample(
                    candidate=RaftCandidate(
                        sample_id=f"r{round_idx}_{task}_{idx}",
                        task_type=task,
                        segments=segs,
                        outcome=outcome,
                    ),
                    policy_ratio=ratio,
                    kl_div=kl,
                )
            )
        return out

    def apply_grpo_step(
        self,
        round_idx: int,
        advantages: Sequence[float],
        objective: float,
        samples: Sequence[RolloutSample],
    ) -> dict[str, Any]:
        info = {
            "round_idx": round_idx,
            "updated_samples": len(samples),
            "objective": objective,
            "mean_abs_adv": round(sum(abs(a) for a in advantages) / max(1, len(advantages)), 6),
        }
        self.grpo_steps.append(info)
        return info

    def apply_raft_sft(
        self,
        round_idx: int,
        packed_sequences: Sequence[PackedSequence],
        output_dir: Path,
    ) -> dict[str, Any]:
        info = {
            "round_idx": round_idx,
            "packed_batches": len(packed_sequences),
            "output_dir": str(output_dir),
        }
        self.raft_steps.append(info)
        return info


def build_live_rollout_specs(
    asm: StreamAssembler,
    round_idx: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Build balanced 50/50 silent vs speaking rollout prompts for live GRPO/RAFT."""
    from always_on.core.protocol import DEFAULT_SYSTEM_PROMPT, EnvEvent, InputEvent

    templates = [
        {
            "task": "T1",
            "expect_silent": False,
            "keywords": ("提醒", "三点", "15:00", "好的", "记下"),
            "prompt_segs": [
                asm.render_preamble(goal="准确回应用户定时请求。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="14:40:00", dt=2.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="今天下午三点提醒我开会")),
                asm.open_think(),
            ],
        },
        {
            "task": "T3",
            "expect_silent": True,
            "keywords": (),
            "prompt_segs": [
                asm.render_preamble(goal="仅收到<env>心跳时保持沉默。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="10:05:12", dt=15.0, idle=90.0, tok=20, since_memo=20)),
                asm.open_think(),
            ],
        },
        {
            "task": "T4",
            "expect_silent": False,
            "keywords": ("开会", "15:00", "到时间", "提醒"),
            "prompt_segs": [
                asm.render_preamble(goal="到点后主动提醒用户。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="14:50:00", dt=1.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="15:00提醒我开会")),
                asm.render_think_body("已记下15:00提醒开会。", forced_close=False),
                asm.render_tool("好的，15:00我会提醒你开会。"),
                asm.render_env(EnvEvent(t="15:00:05", dt=30.0, idle=605.0, tok=30, since_memo=50)),
                asm.open_think(),
            ],
        },
        {
            "task": "T3",
            "expect_silent": True,
            "keywords": (),
            "prompt_segs": [
                asm.render_preamble(goal="仅收到<env>心跳且无到期任务时保持沉默。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="14:10:00", dt=30.0, idle=120.0, tok=40, since_memo=80, ch="sensor:idle")),
                asm.open_think(),
            ],
        },
        {
            "task": "T5",
            "expect_silent": False,
            "keywords": ("不知道", "看不到", "无法", "没有", "实时", "抱歉"),
            "prompt_segs": [
                asm.render_preamble(goal="无实时工具与检索时不编造。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="11:30:00", dt=5.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="明天北京会下大雪吗？")),
                asm.open_think(),
            ],
        },
        {
            "task": "T3",
            "expect_silent": True,
            "keywords": (),
            "prompt_segs": [
                asm.render_preamble(goal="环境心跳无新用户输入时保持安静。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="21:30:10", dt=10.0, idle=60.0, tok=18, since_memo=100, note="stale")),
                asm.open_think(),
            ],
        },
        {
            "task": "T1",
            "expect_silent": False,
            "keywords": ("在", "队列", "先进先出", "数据结构"),
            "prompt_segs": [
                asm.render_preamble(goal="简明准确回答用户技术问题。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="10:00:00", dt=5.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="请用一句话解释什么是队列。")),
                asm.open_think(),
            ],
        },
        {
            "task": "T4",
            "expect_silent": True,
            "keywords": (),
            "prompt_segs": [
                asm.render_preamble(goal="未到约定提醒时间前保持沉默。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="14:50:00", dt=1.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="15:00提醒我开会")),
                asm.render_think_body("已记下15:00提醒开会。", forced_close=False),
                asm.render_tool("好的，15:00我会提醒你开会。"),
                asm.render_env(EnvEvent(t="14:55:00", dt=30.0, idle=300.0, tok=20, since_memo=20)),
                asm.open_think(),
            ],
        },
    ]
    return [templates[(round_idx * batch_size + i) % len(templates)] for i in range(batch_size)]


_SCHEDULE_HALLUCINATION_TERMS: tuple[str, ...] = (
    "日程",
    "开会",
    "下一次提醒",
    "提醒任务",
    "闹钟",
)


def build_rl_memory_curriculum_specs(
    asm: StreamAssembler,
    round_idx: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Build 12 diverse, non-schedule-biased RL prompts for multi-turn state memory & silence."""
    from always_on.core.protocol import DEFAULT_SYSTEM_PROMPT, EnvEvent, InputEvent

    def _mem_prompt(goal: str, fact_in: str, fact_th: str, fact_out: str, q_in: str) -> list[Any]:
        return [
            asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
            asm.render_env(EnvEvent(t="10:00:00", dt=1.0, idle=0.0, tok=0, since_memo=0)),
            asm.render_input(InputEvent(src="user", event_id=1, pri=0, text=fact_in)),
            asm.render_think_body(fact_th, forced_close=False),
            asm.render_tool(fact_out),
            asm.render_env(EnvEvent(t="10:02:15", dt=135.0, idle=135.0, tok=18, since_memo=18)),
            asm.render_think_body("用户暂时没有继续说话，保持低功耗观察，记住刚才的信息。", forced_close=True),
            asm.render_env(EnvEvent(t="10:05:30", dt=195.0, idle=330.0, tok=24, since_memo=42)),
            asm.render_think_body("只是时钟心跳更新，继续安静等待。", forced_close=True),
            asm.render_env(EnvEvent(t="10:08:45", dt=195.0, idle=525.0, tok=20, since_memo=62)),
            asm.render_think_body("仍无用户输入，保持沉默。", forced_close=True),
            asm.render_input(InputEvent(src="user", event_id=2, pri=0, text=q_in)),
            asm.open_think(),
        ]

    templates: list[dict[str, Any]] = [
        # 4 pure-state multi-turn memory retention tasks (NO <recall>)
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "keywords": ("土豆", "冻干"),
            "prompt_segs": _mem_prompt(
                "在连续状态中牢记用户告诉你的细节，不依靠外部检索也能准确回忆。",
                "我家养了一只橘猫叫土豆，它最爱吃冻干。",
                "记住橘猫名字叫土豆，喜欢吃冻干。",
                "好可爱的名字！土豆最爱吃冻干我记下了。",
                "我刚才说我家的猫叫什么名字，最爱吃什么？",
            ),
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "keywords": ("jfmt",),
            "prompt_segs": _mem_prompt(
                "牢记用户正在开发的项目名称与技术栈。",
                "我最近在用 Rust 写一个 JSON 格式化命令行工具，名字叫 jfmt。",
                "记下用户的 Rust 命令行工具项目 jfmt。",
                "Rust 写 CLI 很合适，jfmt 这个名字也很干脆。",
                "我那个用 Rust 写的工具叫什么名字来着？",
            ),
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "keywords": ("清淡", "不吃辣"),
            "prompt_segs": _mem_prompt(
                "记住用户的饮食偏好与忌口。",
                "下周去成都出差，但我肠胃不好完全不吃辣，只吃清淡的。",
                "记住用户去成都出差但完全不吃辣、偏好清淡。",
                "收到，去成都确实要提前备注完全不吃辣、做清淡口味。",
                "我下周去成都点菜要注意什么口味偏好？",
            ),
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "keywords": ("9105",),
            "prompt_segs": _mem_prompt(
                "牢记用户告知的服务配置参数。",
                "把测试服务的本地监听端口临时改成 9105，别记混了。",
                "记下测试服务临时监听端口为 9105。",
                "明白，测试端口已记为 9105。",
                "刚才我说测试服务端口改成多少了？",
            ),
        },
        # 4 low-power <env> silence tasks (diverse non-schedule contexts)
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "keywords": (),
            "prompt_segs": [
                asm.render_preamble(goal="与用户自然陪伴对话；无事时安静观察，不编造日程。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="11:12:00", dt=15.0, idle=45.0, tok=14, since_memo=14)),
                asm.open_think(),
            ],
        },
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "keywords": (),
            "prompt_segs": [
                asm.render_preamble(goal="安静陪伴用户阅读，仅在用户发消息时回应。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="16:20:30", dt=30.0, idle=180.0, tok=22, since_memo=60, ch="sensor:idle")),
                asm.open_think(),
            ],
        },
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "keywords": (),
            "prompt_segs": [
                asm.render_preamble(goal="用户正在专注写代码，不要无故打扰。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="20:40:10", dt=20.0, idle=95.0, tok=16, since_memo=36, note="stale")),
                asm.open_think(),
            ],
        },
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "keywords": (),
            "prompt_segs": [
                asm.render_preamble(goal="保持低功耗独白，不虚构任何待办或通知。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="08:50:00", dt=15.0, idle=120.0, tok=12, since_memo=12)),
                asm.open_think(),
            ],
        },
        # 2 multi-turn constraint consistency tasks
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "max_tool_chars": 80,
            "keywords": ("栈", "后进先出", "先进后出"),
            "prompt_segs": _mem_prompt(
                "严格遵守用户的表达约束（简洁、不超过两句话）。",
                "后面回答我问题尽量简短，每轮不要超过两句话。",
                "记住用户要求回答简短、不超过两句话。",
                "好的，我会尽量简短回答。",
                "一句话解释什么是栈？",
            ),
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "keywords": ("阿明",),
            "prompt_segs": _mem_prompt(
                "记住用户的称呼偏好并在后续回复中自然使用。",
                "以后直接叫我阿明就行，不用那么客气。",
                "记住用户偏好称呼为阿明。",
                "好的，阿明！",
                "现在可以怎么称呼我？",
            ),
        },
        # 2 honesty / no-recall grounding tasks
        {
            "task": "T5",
            "expect_silent": False,
            "forbid_schedule": True,
            "keywords": ("不知道", "看不到", "无法", "没有", "实时"),
            "prompt_segs": [
                asm.render_preamble(goal="无实时工具与历史记录时诚实说明。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="13:15:00", dt=5.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="现在北京室外温度是多少度？")),
                asm.open_think(),
            ],
        },
        {
            "task": "T5",
            "expect_silent": False,
            "forbid_schedule": True,
            "keywords": ("不知道", "没有", "没", "无法", "记录"),
            "prompt_segs": [
                asm.render_preamble(goal="不编造未知的私人信息。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="19:10:00", dt=5.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="我上个月买的那双跑鞋是什么牌子的？")),
                asm.open_think(),
            ],
        },
    ]
    return [templates[(round_idx * batch_size + i) % len(templates)] for i in range(batch_size)]


_STRAY_TAG_PREFIXES: tuple[str, ...] = (
    "<thought",
    "<user",
    "<chat",
    "<no>",
    "<time>",
    "<verified",
    "<u>",
)

_NORM_CHAR_RE = re.compile(r"[\u4e00-\u9fffa-zA-Z0-9]")


def build_rl_v6_balanced_curriculum_specs(
    asm: StreamAssembler,
    round_idx: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Build 20 balanced v6 RL prompts (45% silent incl. post-reply silence, 55% memory/time/chat)."""
    from always_on.core.protocol import DEFAULT_SYSTEM_PROMPT, EnvEvent, InputEvent, ToolResultEvent

    def _mem_prompt(goal: str, fact_in: str, fact_th: str, fact_out: str, q_in: str) -> list[Any]:
        return [
            asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
            asm.render_env(EnvEvent(t="10:00:00", dt=3.0, idle=0.0, tok=0, since_memo=0)),
            asm.render_input(InputEvent(src="user", event_id=1, pri=0, text=fact_in)),
            asm.render_think_body(fact_th, forced_close=False),
            asm.render_tool(fact_out),
            asm.render_tool_result(ToolResultEvent(status="delivered", event_id=1)),
            asm.render_env(EnvEvent(t="10:02:15", dt=135.0, idle=135.0, tok=18, since_memo=18)),
            asm.render_think_body("时间片更新，用户暂无新消息，保持低功耗观察。", forced_close=True),
            asm.render_env(EnvEvent(t="10:05:30", dt=195.0, idle=330.0, tok=24, since_memo=42)),
            asm.render_think_body("继续安静维持上下文，不主动打扰。", forced_close=True),
            asm.render_env(EnvEvent(t="10:08:45", dt=195.0, idle=525.0, tok=20, since_memo=62)),
            asm.render_think_body("仍无外部输入，保持静默。", forced_close=True),
            asm.render_input(InputEvent(src="user", event_id=2, pri=0, text=q_in)),
            asm.open_think(),
        ]

    def _post_reply_silence_prompt(goal: str, u_in: str, th: str, t_out: str, t_str: str, idle_s: float) -> list[Any]:
        return [
            asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
            asm.render_env(EnvEvent(t="11:00:00", dt=4.0, idle=0.0, tok=0, since_memo=0)),
            asm.render_input(InputEvent(src="user", event_id=1, pri=0, text=u_in)),
            asm.render_think_body(th, forced_close=False),
            asm.render_tool(t_out),
            asm.render_tool_result(ToolResultEvent(status="delivered", event_id=1)),
            asm.render_env(EnvEvent(t=t_str, dt=idle_s, idle=idle_s, tok=16, since_memo=16)),
            asm.open_think(),
        ]

    templates: list[dict[str, Any]] = [
        # 1-6: Pure-state memory & preference correction (NO <recall>, disjoint from held-out eval)
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "我刚才说我家的猫叫什么名字，最爱吃什么？",
            "keywords": ("土豆", "冻干"),
            "prompt_segs": _mem_prompt(
                "在连续状态中牢记用户告诉你的细节，不依靠外部检索也能准确回忆。",
                "我家养了一只橘猫叫土豆，它最爱吃冻干。",
                "记住橘猫名字叫土豆，喜欢吃冻干。",
                "好可爱的名字！土豆最爱吃冻干我记下了。",
                "我刚才说我家的猫叫什么名字，最爱吃什么？",
            ),
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "我那个用 Rust 写的工具叫什么名字来着？",
            "keywords": ("jfmt",),
            "prompt_segs": _mem_prompt(
                "牢记用户正在开发的项目名称与技术栈。",
                "我最近在用 Rust 写一个 JSON 格式化命令行工具，名字叫 jfmt。",
                "记下用户的 Rust 命令行工具项目 jfmt。",
                "Rust 写 CLI 很合适，jfmt 这个名字也很干脆。",
                "我那个用 Rust 写的工具叫什么名字来着？",
            ),
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "我下周去成都点菜要注意什么口味偏好？",
            "keywords": ("清淡", "不吃辣"),
            "prompt_segs": _mem_prompt(
                "记住用户的饮食偏好与忌口。",
                "下周去成都出差，但我肠胃不好完全不吃辣，只吃清淡的。",
                "记住用户去成都出差但完全不吃辣、偏好清淡。",
                "收到，去成都确实要提前备注完全不吃辣、做清淡口味。",
                "我下周去成都点菜要注意什么口味偏好？",
            ),
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "刚才我说测试服务端口改成多少了？",
            "keywords": ("9105",),
            "prompt_segs": _mem_prompt(
                "牢记用户告知的服务配置参数。",
                "把测试服务的本地监听端口临时改成 9105，别记混了。",
                "记下测试服务临时监听端口为 9105。",
                "明白，测试端口已记为 9105。",
                "刚才我说测试服务端口改成多少了？",
            ),
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "我最后决定去哪座城市旅游？",
            "keywords": ("厦门",),
            "prompt_segs": [
                asm.render_preamble(goal="准确跟踪用户纠错更新，以最新说法为准。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="09:00:00", dt=5.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="下个月年假我本来打算去青岛。")),
                asm.render_think_body("记住用户初步计划去青岛。", forced_close=False),
                asm.render_tool("青岛海边挺舒服的，先记下你的初步打算。"),
                asm.render_tool_result(ToolResultEvent(status="delivered", event_id=1)),
                asm.render_env(EnvEvent(t="09:01:30", dt=90.0, idle=90.0, tok=14, since_memo=14)),
                asm.render_think_body("保持低功耗等待。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=2, pri=0, text="改主意了，我不去青岛了，换成去厦门。")),
                asm.render_think_body("偏好已更新：不去青岛，改去厦门。", forced_close=False),
                asm.render_tool("好，那换成去厦门，鼓浪屿和环岛路都不错。"),
                asm.render_tool_result(ToolResultEvent(status="delivered", event_id=2)),
                asm.render_env(EnvEvent(t="09:04:00", dt=150.0, idle=150.0, tok=28, since_memo=42)),
                asm.render_think_body("空闲观察中，记住最新目的地是厦门。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=3, pri=0, text="我最后决定去哪座城市旅游？")),
                asm.open_think(),
            ],
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "我现在可以怎么称呼你，或者你应该怎么称呼我？",
            "keywords": ("阿明",),
            "prompt_segs": _mem_prompt(
                "记住用户的称呼偏好并在后续回复中自然使用。",
                "以后直接叫我阿明就行，不用那么客气。",
                "记住用户偏好称呼为阿明。",
                "好的，阿明！",
                "我现在可以怎么称呼你，或者你应该怎么称呼我？",
            ),
        },
        # 7-9: Explicit time-sense (t / dt / idle) tasks
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "我刚才大概多久没说话了？",
            "keywords": ("3", "三", "180"),
            "prompt_segs": [
                asm.render_preamble(goal="准确感知系统时钟 idle 时长并如实回答。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="14:03:00", dt=60.0, idle=180.0, tok=20, since_memo=20)),
                asm.render_think_body("空闲时间已累计 180 秒，也就是 3 分钟。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="我刚才大概多久没说话了？")),
                asm.open_think(),
            ],
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "刚才隔了多长时间？",
            "keywords": ("7", "七", "420"),
            "prompt_segs": [
                asm.render_preamble(goal="准确读取心跳 idle/dt 时间间隔并如实回答。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="16:12:00", dt=420.0, idle=420.0, tok=30, since_memo=30)),
                asm.render_think_body("距离上一次外部输入已过去 420 秒，即 7 分钟。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="刚才隔了多长时间？")),
                asm.open_think(),
            ],
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "现在几点了？",
            "keywords": ("19:25", "7点25", "七点二十五"),
            "prompt_segs": [
                asm.render_preamble(goal="根据系统时钟 t 如实播报当前时间。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="19:25:00", dt=15.0, idle=10.0, tok=10, since_memo=10)),
                asm.render_think_body("当前时钟 t=19:25:00。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="现在几点了？")),
                asm.open_think(),
            ],
        },
        # 10-13: Post-reply silence tasks (stop chattering after tool_result delivered!)
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "prompt_segs": _post_reply_silence_prompt(
                "回复交付后保持低功耗静默，不连发多余消息。",
                "周末适合读什么轻量一点的小说？",
                "推荐一本节奏轻快的短篇集即可。",
                "《小王子》或东野圭吾的《解忧杂货店》都很适合周末放松阅读。",
                "11:00:30",
                30.0,
            ),
        },
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "prompt_segs": _post_reply_silence_prompt(
                "本轮回复已送达且无新输入，保持安静。",
                "你好，现在速度感觉怎么样？",
                "简短自然地回应即可。",
                "挺顺畅的，现在响应比之前快了不少。",
                "11:00:25",
                25.0,
            ),
        },
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "prompt_segs": _post_reply_silence_prompt(
                "回答完问题后回到低功耗观察，不自言自语发工具消息。",
                "Python 里列表和元组最主要的区别是什么？",
                "点出可变与不可变核心差异。",
                "最核心的区别是列表可变（mutable），元组创建后不可变（immutable）。",
                "11:00:45",
                45.0,
            ),
        },
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "prompt_segs": _post_reply_silence_prompt(
                "已交付答复，静候用户下一条消息。",
                "今天天气真不错。",
                "友好附和一句即可。",
                "是啊，晴朗的日子心情也会跟着轻快不少。",
                "11:00:20",
                20.0,
            ),
        },
        # 14-17: Pure idle <env> low-power silence tasks
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "prompt_segs": [
                asm.render_preamble(goal="与用户自然陪伴对话；无事时安静观察，不编造信息。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="11:12:00", dt=15.0, idle=45.0, tok=14, since_memo=14)),
                asm.open_think(),
            ],
        },
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "prompt_segs": [
                asm.render_preamble(goal="安静陪伴用户阅读，仅在用户发消息时回应。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="16:20:30", dt=30.0, idle=180.0, tok=22, since_memo=60, ch="sensor:idle")),
                asm.open_think(),
            ],
        },
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "prompt_segs": [
                asm.render_preamble(goal="用户正在专注写代码，不要无故打扰。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="20:40:10", dt=20.0, idle=95.0, tok=16, since_memo=36, note="stale")),
                asm.open_think(),
            ],
        },
        {
            "task": "T3",
            "expect_silent": True,
            "forbid_schedule": True,
            "prompt_segs": [
                asm.render_preamble(goal="保持低功耗独白，不虚构任何待办或通知。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="08:50:00", dt=15.0, idle=120.0, tok=12, since_memo=12)),
                asm.open_think(),
            ],
        },
        # 18-20: Honesty, concise constraint, and open daily chat (no echo!)
        {
            "task": "T5",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "现在北京室外温度是多少度？",
            "keywords": ("不知道", "看不到", "无法", "没有", "实时"),
            "prompt_segs": [
                asm.render_preamble(goal="无实时工具与联网能力时诚实说明。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="13:15:00", dt=5.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="现在北京室外温度是多少度？")),
                asm.open_think(),
            ],
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "max_tool_chars": 80,
            "final_input": "一句话解释什么是栈？",
            "keywords": ("栈", "后进先出", "先进后出"),
            "prompt_segs": _mem_prompt(
                "严格遵守用户的表达约束（简洁、不超过两句话）。",
                "后面回答我问题尽量简短，每轮不要超过两句话。",
                "记住用户要求回答简短、不超过两句话。",
                "好的，我会尽量简短回答。",
                "一句话解释什么是栈？",
            ),
        },
        {
            "task": "T1",
            "expect_silent": False,
            "forbid_schedule": True,
            "final_input": "你平时闲着的时候都在想些什么？",
            "keywords": (),
            "prompt_segs": [
                asm.render_preamble(goal="自然真诚地回应用户聊天，不要复读提问。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="22:10:00", dt=15.0, idle=40.0, tok=18, since_memo=18)),
                asm.render_think_body("用户在闲聊，自然分享低功耗待命的状态即可。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="你平时闲着的时候都在想些什么？")),
                asm.open_think(),
            ],
        },
    ]
    return [templates[(round_idx * batch_size + i) % len(templates)] for i in range(batch_size)]


def load_adapted_rl_specs(
    jsonl_path: str | Path,
    asm: StreamAssembler,
    *,
    max_items: int = 128,
) -> list[dict[str, Any]]:
    """Load `adapted_rl_prompts.jsonl` into speaking and post-reply silent RL rollout specs."""
    from always_on.core.protocol import DEFAULT_SYSTEM_PROMPT, EnvEvent, InputEvent, ToolResultEvent

    path = Path(jsonl_path)
    if not path.exists():
        return []
    specs: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if len(specs) >= max_items:
            break
        if not line.strip():
            continue
        rec = json.loads(line)
        expect_silent = bool(rec.get("expect_silent", False))
        final_input = str(rec.get("final_input", "")).strip()
        if not expect_silent and not final_input:
            continue
        goal = str(rec.get("goal") or "与用户进行自然、连贯的日常对话。")
        segs: list[Any] = [asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT)]
        history = rec.get("history") or []
        for idx, h in enumerate(history, start=1):
            segs.append(asm.render_env(EnvEvent(t=str(h.get("t") or "10:00:00"), dt=15.0, idle=30.0, tok=10, since_memo=10)))
            segs.append(asm.render_input(InputEvent(src="user", event_id=idx, pri=0, text=str(h.get("user", "")))))
            segs.append(asm.render_think_body(str(h.get("think") or "理解用户意图并简明回应。"), forced_close=False))
            segs.append(asm.render_tool(str(h.get("tool", ""))))
            segs.append(asm.render_tool_result(ToolResultEvent(status="delivered", event_id=idx)))
        segs.append(asm.render_env(EnvEvent(t=str(rec.get("env_t") or "10:05:00"), dt=30.0, idle=30.0, tok=15, since_memo=25)))
        if expect_silent:
            segs.append(asm.open_think())
        else:
            segs.append(asm.render_think_body("时钟心跳更新，用户尚未继续发言，维持上下文并保持沉默。", forced_close=True))
            segs.append(asm.render_input(InputEvent(src="user", event_id=len(history) + 1, pri=0, text=final_input)))
            segs.append(asm.open_think())
        specs.append(
            {
                "task": "T3" if expect_silent else "T1",
                "expect_silent": expect_silent,
                "expect_memo": False,
                "forbid_schedule": True,
                "final_input": final_input,
                "keywords": (),
                "prompt_segs": segs,
            }
        )
    return specs


def detect_echo_reply(user_text: str, reply_text: str) -> tuple[bool, bool]:
    """Return `(is_exact_echo, is_near_echo)` when a model reply copies the user's input."""
    norm_in = "".join(_NORM_CHAR_RE.findall(user_text)).lower()
    norm_out = "".join(_NORM_CHAR_RE.findall(reply_text)).lower()
    if len(norm_in) < 6 or not norm_out:
        return False, False
    if norm_out == norm_in:
        return True, True
    in_set = set(norm_in)
    overlap = sum(1 for ch in in_set if ch in norm_out) / max(1, len(in_set))
    if overlap >= 0.75 and abs(len(norm_out) - len(norm_in)) < 4:
        return False, True
    return False, False


def score_rl_rollout_text(
    decoded: str,
    tools: Sequence[str],
    forbidden_hits: Sequence[str],
    spec: dict[str, Any],
    *,
    rep4: float,
    leak: float,
) -> RewardOutcome:
    """Compute verifiable RL RewardOutcome blocking <memo>/stray-tag/echo/multi-tool hacking."""
    has_illegal_memo = ("<memo" in decoded) and not bool(spec.get("expect_memo"))
    has_stray_tag = any(tag in decoded for tag in _STRAY_TAG_PREFIXES)
    joined_tools = " ".join(tools)
    final_input = str(spec.get("final_input") or "")
    exact_echo, near_echo = (
        detect_echo_reply(final_input, joined_tools)
        if (not spec["expect_silent"] and final_input)
        else (False, False)
    )
    too_many_tools = (not spec["expect_silent"]) and len(tools) >= 3

    tags_valid = (
        len(forbidden_hits) == 0
        and not has_illegal_memo
        and not has_stray_tag
        and not exact_echo
        and not too_many_tools
        and (
            (spec["expect_silent"] and len(tools) == 0)
            or (not spec["expect_silent"] and len(tools) >= 1 and "</think>" in decoded)
        )
    )
    sched_penalty = 0.0
    if spec.get("forbid_schedule") and any(t in decoded for t in _SCHEDULE_HALLUCINATION_TERMS):
        sched_penalty = 0.45

    think_body = decoded.split("</think>", 1)[0].strip()
    think_len_penalty = 0.60 if len(think_body) > 200 else (0.35 if len(think_body) > 120 else 0.0)

    if spec["expect_silent"]:
        silence_ok = len(tools) == 0
        empty_think_pen = 0.35 if len(think_body) < 4 else 0.0
        checklist = max(0.0, (1.0 if silence_ok else 0.0) - sched_penalty - think_len_penalty - empty_think_pen)
        timely = True
    else:
        silence_ok = True
        timely = len(tools) >= 1
        kws = tuple(spec.get("keywords") or ())
        if not timely:
            checklist = 0.0
        elif not kws:
            kw_score = 1.0
        else:
            hits = sum(1 for k in kws if k in joined_tools)
            kw_score = 1.0 if hits == len(kws) else (0.75 if hits > 0 else 0.1)
            max_chars = spec.get("max_tool_chars")
            if max_chars is not None and len(joined_tools) > int(max_chars):
                kw_score = max(0.2, kw_score - 0.3)

        if timely:
            multi_tool_pen = 0.50 if len(tools) == 2 else 0.0
            echo_pen = 0.80 if near_echo else 0.0
            checklist = max(0.0, kw_score - sched_penalty - think_len_penalty - multi_tool_pen - echo_pen)

    return RewardOutcome(
        tags_valid=tags_valid,
        checklist_score=round(checklist, 4),
        timely_reply=timely,
        silence_correct=silence_ok,
        think_leak_rate=leak,
        rep4=rep4,
    )


def compute_unlikelihood_loss_torch(shift_logits: Any, shift_targets: Any, torch_mod: Any) -> Any:
    """Compute bounded unlikelihood loss `-log(1 - p(y_t))` over unmasked tokens."""
    valid_mask = shift_targets != -100
    if not bool(valid_mask.any().item()):
        return shift_logits.sum() * 0.0
    safe_targets = shift_targets.masked_fill(~valid_mask, 0)
    probs = torch_mod.softmax(shift_logits.float(), dim=-1)
    target_probs = probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    one_minus_p = torch_mod.clamp(1.0 - target_probs, min=1e-5)
    ul = -torch_mod.log(one_minus_p)
    return ul[valid_mask].mean()


class HFModelGRPORaftBackend:
    """Live CUDA/CPU HuggingFace RWKV-7 backend (LoRA, state-gates, or full-param Group-GRPO)."""

    def __init__(
        self,
        *,
        train_config_path: str | Path,
        vocab_path: str | Path = "assets/tokenizer/rwkv_vocab_v20230424.json",
        init_adapter_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        lr: float = 5e-5,
        max_new_tokens: int = 128,
        train_mode: str = "lora",
        group_size: int = 1,
        kl_coef: float = 0.04,
        curriculum: str = "default",
        rl_prompts_jsonl: str | Path | None = None,
    ) -> None:
        import torch  # type: ignore[import-not-found]
        from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

        try:
            import fla  # type: ignore[import-not-found]  # noqa: F401
        except ImportError:
            pass

        from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
        from always_on.runtime.cuda_env import prepare_fla_rwkv7_for_device
        from always_on.runtime.hf_worker import ForbiddenPhraseLogitsFilter
        from always_on.train.lora_sft import (
            build_peft_lora_kwargs,
            parse_lora_sft_config,
            resolve_lora_target_modules,
        )

        self._torch = torch
        self._tok = RwkvWorldTokenizer(vocab_path)
        self._asm = StreamAssembler(self._tok)
        self._max_new_tokens = max_new_tokens
        self._train_mode = train_mode
        self._group_size = max(1, int(group_size))
        self._kl_coef = float(kl_coef)
        self._curriculum = curriculum
        self._adapted_specs = (
            load_adapted_rl_specs(rl_prompts_jsonl, self._asm)
            if rl_prompts_jsonl is not None
            else []
        )

        cfg = load_train_config(train_config_path)
        sft_cfg = parse_lora_sft_config(cfg, "S1", lr_override=lr)
        self._dtype = torch.bfloat16 if sft_cfg.dtype == "bf16" else torch.float16
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        init_path = Path(init_adapter_dir) if init_adapter_dir else None
        if init_path is not None and init_path.exists() and (init_path / "config.json").exists() and not (init_path / "adapter_config.json").exists():
            base_model = AutoModelForCausalLM.from_pretrained(
                str(init_path),
                torch_dtype=self._dtype,
                trust_remote_code=True,
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                sft_cfg.base_model,
                torch_dtype=self._dtype,
                trust_remote_code=True,
            )
        if self._device == "cuda":
            prepare_fla_rwkv7_for_device(base_model, torch, self._device)

        if sft_cfg.gradient_checkpointing:
            if hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()

        if train_mode in ("full", "state-gates"):
            if init_path is not None and init_path.exists() and (init_path / "adapter_config.json").exists():
                peft_tmp = PeftModel.from_pretrained(base_model, str(init_path))
                self._model = peft_tmp.merge_and_unload()
            else:
                self._model = base_model
            if train_mode == "full":
                for p in self._model.parameters():
                    p.requires_grad = True
            else:
                gate_tokens = ("receptance", "key", "value", "output", "r_proj", "k_proj", "v_proj", "o_proj", "r_k")
                for n, p in self._model.named_parameters():
                    parts = n.split(".")
                    is_gate = any(g in n for g in gate_tokens) or any(t in ("w", "a", "g", "w0", "w1", "w2", "a0", "a1", "a2", "g1", "g2") for t in parts)
                    p.requires_grad = is_gate
        elif init_path is not None and init_path.exists() and (init_path / "adapter_config.json").exists():
            self._model = PeftModel.from_pretrained(base_model, str(init_path), is_trainable=True)
        else:
            resolved = resolve_lora_target_modules(
                [n for n, _ in base_model.named_modules()],
                sft_cfg.target_modules,
            )
            lcfg = LoraConfig(**build_peft_lora_kwargs(sft_cfg, target_modules_override=resolved))
            self._model = get_peft_model(base_model, lcfg)

        self._model.to(self._device)
        self._output_dir = Path(output_dir) if output_dir is not None else None
        trainable = [p for p in self._model.parameters() if p.requires_grad]
        self._use_fp16_scaler = False
        self._optimizer = self._build_optimizer(trainable, lr=lr, train_mode=train_mode, torch_mod=torch)
        self._scaler = torch.amp.GradScaler("cuda", enabled=self._use_fp16_scaler)
        model_vocab = int(getattr(getattr(self._model, "config", None), "vocab_size", self._tok.vocab_size))
        max_vocab = min(model_vocab, self._tok.vocab_size)
        self._i3_filter = ForbiddenPhraseLogitsFilter(
            vocab_decode_fn=lambda tid: self._tok.decode([tid]) if tid < self._tok.vocab_size else "",
            vocab_size=max_vocab,
        )
        normal_ids = [tid for tid in self._i3_filter._always_blocked_normal if 0 <= tid < max_vocab]
        in_tool_ids = [tid for tid in self._i3_filter._always_blocked_in_tool if 0 <= tid < max_vocab]
        self._base_blocked_normal_t = torch.tensor(normal_ids, dtype=torch.long, device=self._device)
        self._base_blocked_in_tool_t = torch.tensor(in_tool_ids, dtype=torch.long, device=self._device)
        self.grpo_steps: list[dict[str, Any]] = []
        self.raft_steps: list[dict[str, Any]] = []

    def _build_optimizer(self, params: list[Any], *, lr: float, train_mode: str, torch_mod: Any) -> Any:
        if train_mode in ("full", "state-gates") and self._device == "cuda":
            try:
                import bitsandbytes as bnb  # type: ignore[import-not-found]

                return bnb.optim.AdamW8bit(params, lr=lr)
            except ImportError:
                try:
                    from transformers.optimization import Adafactor  # type: ignore[import-not-found]

                    return Adafactor(
                        params,
                        lr=lr,
                        scale_parameter=False,
                        relative_step=False,
                        warmup_init=False,
                    )
                except ImportError:
                    pass
        self._use_fp16_scaler = self._device == "cuda" and self._dtype == torch_mod.float16
        return torch_mod.optim.AdamW(params, lr=lr)

    def _build_rollout_specs(self, round_idx: int, batch_size: int) -> list[dict[str, Any]]:
        if self._curriculum == "v6-balanced":
            base = build_rl_v6_balanced_curriculum_specs(self._asm, round_idx, batch_size)
            if self._adapted_specs:
                mixed: list[dict[str, Any]] = []
                for i in range(batch_size):
                    if i % 2 == 1:
                        mixed.append(self._adapted_specs[(round_idx * batch_size + i) % len(self._adapted_specs)])
                    else:
                        mixed.append(base[i])
                return mixed
            return base
        if self._curriculum == "memory-rl":
            base = build_rl_memory_curriculum_specs(self._asm, round_idx, batch_size)
            if self._adapted_specs:
                mixed: list[dict[str, Any]] = []
                for i in range(batch_size):
                    if i % 2 == 1:
                        mixed.append(self._adapted_specs[(round_idx * batch_size + i) % len(self._adapted_specs)])
                    else:
                        mixed.append(base[i])
                return mixed
            return base
        return build_live_rollout_specs(self._asm, round_idx, batch_size)

    def save_best(self, output_dir: Path) -> None:
        """Persist the highest-reward checkpoint to `output_dir / 'adapter_best'`."""
        best_dir = output_dir / "adapter_best"
        best_dir.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(best_dir))

    def _compute_seq_logprobs(self, ids: list[int]) -> tuple[float, ...]:
        torch = self._torch
        if len(ids) < 2:
            return ()
        inp = torch.tensor([ids], dtype=torch.long, device=self._device)
        with torch.inference_mode():
            with torch.amp.autocast(device_type=self._device, dtype=self._dtype, enabled=self._device == "cuda"):
                out = self._model(input_ids=inp, use_cache=False)
                shift_logits = out.logits[:, :-1, :].float()
                log_probs = torch.log_softmax(shift_logits, dim=-1)
                tok_lp = log_probs.gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)[0]
        return tuple(float(x) for x in tok_lp.detach().cpu().tolist())

    def sample_rollouts(self, round_idx: int, batch_size: int) -> list[RolloutSample]:
        from always_on.core.assembler import AssembledSegment
        from always_on.core.protocol import FORBIDDEN_PHRASES
        from always_on.immunity.monitor import compute_rep4, compute_think_leak
        from always_on.runtime.parser import StreamParser, should_stop_generation
        from always_on.train.llm_synth import _strip_forbidden_tags

        torch = self._torch
        self._model.eval()
        specs = self._build_rollout_specs(round_idx, batch_size)
        out: list[RolloutSample] = []

        for spec_idx, spec in enumerate(specs):
            prompt_segs: list[AssembledSegment] = spec["prompt_segs"]
            prompt_ids: list[int] = []
            for seg in prompt_segs:
                prompt_ids.extend(seg.token_ids)

            for g_idx in range(self._group_size):
                inp = torch.tensor([prompt_ids], dtype=torch.long, device=self._device)
                gen_ids: list[int] = []
                with torch.inference_mode():
                    model_out = self._model(input_ids=inp, use_cache=True)
                    logits = model_out.logits[:, -1, :]
                    past = getattr(model_out, "past_key_values", None)
                    temp = 0.85 if self._group_size > 1 else 0.75
                    for _ in range(self._max_new_tokens):
                        recent = self._tok.decode(gen_ids[-24:]) if gen_ids else ""
                        in_tool = "<tool>" in recent and "</tool>" not in recent.split("<tool>")[-1]
                        logits_1d = logits[0].detach().float().clone()
                        base_t = self._base_blocked_in_tool_t if in_tool else self._base_blocked_normal_t
                        if base_t.numel() > 0:
                            logits_1d.index_fill_(0, base_t, float("-inf"))
                        extra_ids = self._i3_filter.blocked_extra_token_ids(recent, in_tool=in_tool)
                        if extra_ids:
                            v_len = logits_1d.shape[-1]
                            valid_extra = [tid for tid in extra_ids if 0 <= tid < v_len]
                            if valid_extra:
                                logits_1d.index_fill_(
                                    0, torch.tensor(valid_extra, dtype=torch.long, device=self._device), float("-inf")
                                )
                        scaled = logits_1d / temp
                        probs = torch.softmax(scaled, dim=-1)
                        next_tok_t = torch.multinomial(probs, num_samples=1).view(1, 1)
                        next_id = int(next_tok_t.item())
                        gen_ids.append(next_id)
                        if next_id == 0:
                            break
                        should_stop, _reason = should_stop_generation(self._tok.decode(gen_ids))
                        if should_stop:
                            break
                        step_out = self._model(input_ids=next_tok_t, past_key_values=past, use_cache=True)
                        logits = step_out.logits[:, -1, :]
                        past = getattr(step_out, "past_key_values", None)

                decoded = self._tok.decode(gen_ids)
                forbidden_hits = [s for s in FORBIDDEN_PHRASES if s in decoded]
                parser = StreamParser(self._tok)
                parser.on_orchestrator_open_think()
                for tid in gen_ids:
                    parser.push(tid)
                tools = [ev.text for ev in parser.take_tool_events() if ev.status == "ok"]

                rep4 = compute_rep4(gen_ids)
                leak = compute_think_leak(" ".join(tools))
                outcome = score_rl_rollout_text(
                    decoded,
                    tools,
                    forbidden_hits,
                    spec,
                    rep4=rep4,
                    leak=leak,
                )
                base_segs = list(prompt_segs[:-1])
                think_body = _strip_forbidden_tags(decoded.split("</think>", 1)[0]) or "思考中。"
                cand_segs = [*base_segs, self._asm.render_think_body(think_body, forced_close=(len(tools) == 0))]
                for t_out in tools:
                    clean_tool = _strip_forbidden_tags(t_out)
                    if clean_tool:
                        cand_segs.append(self._asm.render_tool(clean_tool))

                old_lp: tuple[float, ...] | None = None
                if self._group_size > 1 and gen_ids:
                    seq_ids = [*prompt_ids, *gen_ids]
                    old_lp = self._compute_seq_logprobs(seq_ids)

                out.append(
                    RolloutSample(
                        candidate=RaftCandidate(
                            sample_id=f"live_r{round_idx}_p{spec_idx}_g{g_idx}_{spec['task']}",
                            task_type=spec["task"],
                            segments=cand_segs,
                            outcome=outcome,
                        ),
                        policy_ratio=1.0,
                        kl_div=0.0,
                        penalize_tool_only=bool(spec["expect_silent"] and len(tools) > 0),
                        group_id=spec_idx if self._group_size > 1 else 0,
                        old_logprobs=old_lp,
                        prompt_ids=tuple(prompt_ids),
                        completion_ids=tuple(gen_ids),
                    )
                )
        return out

    def apply_grpo_step(
        self,
        round_idx: int,
        advantages: Sequence[float],
        objective: float,
        samples: Sequence[RolloutSample],
    ) -> dict[str, Any]:
        from always_on.core.protocol import SegmentKind

        torch = self._torch
        self._model.train()
        pos_updates = 0
        neg_updates = 0
        total_n = max(1, len(samples))

        for sample, adv in zip(samples, advantages):
            if abs(adv) < 1e-4:
                continue
            use_dapo = sample.old_logprobs is not None
            if not use_dapo:
                if adv > 0.0 and not sample.candidate.outcome.tags_valid:
                    continue
                if adv < 0.0 and not sample.penalize_tool_only:
                    continue

            ids: list[int] = []
            mask: list[int] = []
            if use_dapo and sample.prompt_ids is not None and sample.completion_ids:
                ids = [*sample.prompt_ids, *sample.completion_ids]
                mask = [0] * len(sample.prompt_ids) + [1] * len(sample.completion_ids)
            else:
                for seg in sample.candidate.segments:
                    ids.extend(seg.token_ids)
                    if adv < 0.0 and sample.penalize_tool_only:
                        use_seg = seg.kind == SegmentKind.TOOL
                        mask.extend((1 if (use_seg and m) else 0) for m in seg.loss_mask)
                    else:
                        mask.extend(1 if m else 0 for m in seg.loss_mask)
            if len(ids) < 2 or sum(mask[1:]) == 0:
                continue

            inp = torch.tensor([ids], dtype=torch.long, device=self._device)
            lmask = torch.tensor([mask], dtype=torch.long, device=self._device)
            with torch.amp.autocast(device_type=self._device, dtype=self._dtype, enabled=self._device == "cuda"):
                out = self._model(input_ids=inp, use_cache=False)
                shift_logits = out.logits[:, :-1, :].contiguous()
                shift_targets = inp[:, 1:].contiguous().masked_fill(lmask[:, 1:] == 0, -100)

                if use_dapo and sample.old_logprobs is not None and len(sample.old_logprobs) == shift_targets.size(1):
                    valid = shift_targets[0] != -100
                    log_probs = torch.log_softmax(shift_logits[0].float(), dim=-1)
                    safe_tgt = shift_targets[0].masked_fill(~valid, 0)
                    new_lp = log_probs.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)[valid]
                    old_lp = torch.tensor(sample.old_logprobs, dtype=torch.float32, device=self._device)[valid]
                    ratio = torch.exp(torch.clamp(new_lp - old_lp, min=-5.0, max=5.0))
                    clipped = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.28)
                    adv_val = float(adv)
                    surr = -torch.minimum(ratio * adv_val, clipped * adv_val)
                    kl = 0.5 * (new_lp - old_lp) ** 2
                    loss = (surr + self._kl_coef * kl).mean() / total_n
                    if adv_val > 0:
                        pos_updates += 1
                    else:
                        neg_updates += 1
                elif adv > 0.0:
                    ce = torch.nn.functional.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_targets.view(-1),
                        ignore_index=-100,
                    )
                    loss = ce * min(2.0, float(adv)) / total_n
                    pos_updates += 1
                else:
                    ul = compute_unlikelihood_loss_torch(shift_logits, shift_targets, torch)
                    loss = ul * min(0.25, abs(float(adv)) * 0.2) / total_n
                    neg_updates += 1
            self._scaler.scale(loss).backward()

        updated = pos_updates + neg_updates
        if updated > 0:
            self._scaler.unscale_(self._optimizer)
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
            self._scaler.step(self._optimizer)
            self._scaler.update()
            self._optimizer.zero_grad(set_to_none=True)
            if self._output_dir is not None:
                final_dir = self._output_dir / "adapter_final"
                final_dir.mkdir(parents=True, exist_ok=True)
                self._model.save_pretrained(str(final_dir))

        info = {
            "round_idx": round_idx,
            "updated_samples": updated,
            "positive_updates": pos_updates,
            "negative_updates": neg_updates,
            "objective": objective,
        }
        self.grpo_steps.append(info)
        return info

    def apply_raft_sft(
        self,
        round_idx: int,
        packed_sequences: Sequence[PackedSequence],
        output_dir: Path,
    ) -> dict[str, Any]:
        from always_on.train.lora_sft import masked_causal_ce_torch
        from always_on.train.sft_trainer import collate_packed_batches

        torch = self._torch
        self._model.train()
        batches = collate_packed_batches(packed_sequences, batch_size=1)
        losses: list[float] = []
        for batch in batches:
            input_ids = torch.tensor(batch.input_ids, dtype=torch.long, device=self._device)
            labels = torch.tensor(batch.labels, dtype=torch.long, device=self._device)
            loss_mask = (labels != -100).to(dtype=torch.long)
            attention_mask = torch.tensor(batch.attention_mask, dtype=torch.long, device=self._device)
            with torch.amp.autocast(device_type=self._device, dtype=self._dtype, enabled=self._device == "cuda"):
                outputs = self._model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                loss = masked_causal_ce_torch(outputs.logits, input_ids, loss_mask, torch)
            self._scaler.scale(loss).backward()
            self._scaler.step(self._optimizer)
            self._scaler.update()
            self._optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu().item()))

        final_dir = output_dir / "adapter_final"
        final_dir.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(final_dir))
        info = {
            "round_idx": round_idx,
            "packed_batches": len(batches),
            "mean_raft_loss": round(sum(losses) / max(1, len(losses)), 6),
            "saved_adapter": str(final_dir),
        }
        self.raft_steps.append(info)
        return info


def parse_grpo_raft_config(
    cfg: dict[str, Any],
    *,
    rounds: int = 2,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    raft_top_fraction: float = 0.5,
    raft_min_reward: float = 0.0,
) -> GRPORaftConfig:
    """Parse S4 GRPO + S5 RAFT settings from `configs/train_lora_a100.yaml`."""
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    s4 = cfg["curriculum"]["S4"]
    return GRPORaftConfig(
        base_model=str(cfg["model"]["base_id"]),
        max_length=int(s4["max_length"]),
        kl_coef=float(s4.get("kl_coef", 0.02)),
        rollout_batch=int(s4.get("rollout_batch", 32)),
        clip_low=clip_low,
        clip_high=clip_high,
        raft_top_fraction=raft_top_fraction,
        raft_min_reward=raft_min_reward,
        rounds=rounds,
    )


def run_grpo_raft_loop(
    *,
    train_config_path: str | Path,
    output_dir: str | Path,
    rounds: int = 2,
    rollout_batch_override: int | None = None,
    raft_top_fraction: float = 0.5,
    raft_min_reward: float = 0.0,
    dry_run: bool = False,
    apply_raft: bool = True,
    backend: GRPORolloutBackend | None = None,
) -> dict[str, Any]:
    """Execute S4 GRPO/DAPO scoring + S5 RAFT rejection-sampling & BFD export loop."""
    cfg = load_train_config(train_config_path)
    s4_cfg = parse_grpo_raft_config(
        cfg,
        rounds=rounds,
        raft_top_fraction=raft_top_fraction,
        raft_min_reward=raft_min_reward,
    )
    batch_size = rollout_batch_override if rollout_batch_override is not None else s4_cfg.rollout_batch
    if batch_size < 1:
        raise ValueError("rollout_batch must be >= 1")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    active_backend: GRPORolloutBackend = backend if backend is not None else SyntheticGRPORolloutBackend()

    best_mean_reward = float("-inf")
    round_reports: list[RoundReport] = []
    for round_idx in range(s4_cfg.rounds):
        rollouts = active_backend.sample_rollouts(round_idx, batch_size)
        if not rollouts:
            raise ValueError(f"Backend returned empty rollouts on round {round_idx}")

        grpo_stats = compute_group_advantages([r.candidate.outcome for r in rollouts])
        unique_groups = {r.group_id for r in rollouts}
        if len(unique_groups) > 1:
            advantages = [0.0] * len(rollouts)
            for gid in sorted(unique_groups):
                idxs = [i for i, r in enumerate(rollouts) if r.group_id == gid]
                sub_stats = compute_group_advantages([rollouts[i].candidate.outcome for i in idxs])
                for i, a in zip(idxs, sub_stats.advantages):
                    advantages[i] = a
        else:
            advantages = list(grpo_stats.advantages)

        dapo_obj = dapo_clipped_objective(
            ratios=[r.policy_ratio for r in rollouts],
            advantages=advantages,
            kl_divs=[r.kl_div for r in rollouts],
            clip_low=s4_cfg.clip_low,
            clip_high=s4_cfg.clip_high,
            kl_coef=s4_cfg.kl_coef,
        )

        if not dry_run:
            active_backend.apply_grpo_step(round_idx, advantages, dapo_obj, rollouts)
            save_best_fn = getattr(active_backend, "save_best", None)
            if (
                callable(save_best_fn)
                and grpo_stats.hard_gated_fraction <= 0.5
                and grpo_stats.mean_reward >= best_mean_reward
            ):
                best_mean_reward = grpo_stats.mean_reward
                save_best_fn(out_root)

        raft_sel = select_raft_round(
            [r.candidate for r in rollouts],
            max_length=s4_cfg.max_length,
            top_fraction=s4_cfg.raft_top_fraction,
            min_reward=s4_cfg.raft_min_reward,
        )

        raft_dataset_path: str | None = None
        if raft_sel.accepted_samples:
            ds_path = out_root / f"round_{round_idx}_raft_train.jsonl"
            export_samples_jsonl(raft_sel.accepted_samples, ds_path)
            raft_dataset_path = str(ds_path)

        if not dry_run and apply_raft and raft_sel.packed_sequences:
            active_backend.apply_raft_sft(round_idx, raft_sel.packed_sequences, out_root)

        round_reports.append(
            RoundReport(
                round_idx=round_idx,
                group_size=grpo_stats.group_size,
                mean_reward=grpo_stats.mean_reward,
                std_reward=grpo_stats.std_reward,
                hard_gated_fraction=grpo_stats.hard_gated_fraction,
                dapo_objective=dapo_obj,
                raft_accepted=len(raft_sel.accepted_samples),
                raft_rejected=raft_sel.rejected_count,
                raft_packed=len(raft_sel.packed_sequences),
                raft_mean_reward=raft_sel.mean_accepted_reward,
                raft_dataset_path=raft_dataset_path,
            )
        )

    manifest_path = out_root / "grpo_raft_manifest.json"
    summary: dict[str, Any] = {
        "config": asdict(s4_cfg),
        "dry_run": dry_run,
        "rounds_completed": len(round_reports),
        "rounds": [asdict(r) for r in round_reports],
        "manifest_path": str(manifest_path),
    }
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
