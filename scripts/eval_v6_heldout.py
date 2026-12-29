"""Strict Held-Out 22-probe evaluation suite for Always-On RWKV v6 (zero train overlap)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler, Tokenizer
from always_on.core.protocol import DEFAULT_SYSTEM_PROMPT, FORBIDDEN_PHRASES, EnvEvent, InputEvent, ToolResultEvent
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.parser import StreamParser, should_stop_generation
from always_on.runtime.worker import MockWorker, ModelWorker, SamplingConfig
from always_on.train.grpo_raft_engine import detect_echo_reply


@dataclass(frozen=True)
class HeldOutProbe:
    """Single held-out verification probe."""

    probe_id: str
    category: str  # memory | time_sense | silence | conversation
    prompt_segs: list[Any]
    expect_silent: bool
    keywords_all: tuple[str, ...] = ()
    keywords_any: tuple[str, ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    final_input: str = ""
    dry_run_reply: str = ""


def build_v6_heldout_probes(asm: StreamAssembler) -> list[HeldOutProbe]:
    """Build 22 strictly held-out probes (never present in SFT or RL training data)."""
    probes: list[HeldOutProbe] = []

    def _mem_segs(goal: str, f_in: str, f_th: str, f_out: str, q_in: str) -> list[Any]:
        return [
            asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
            asm.render_env(EnvEvent(t="10:00:00", dt=3.0, idle=0.0, tok=0, since_memo=0)),
            asm.render_input(InputEvent(src="user", event_id=1, pri=0, text=f_in)),
            asm.render_think_body(f_th, forced_close=False),
            asm.render_tool(f_out),
            asm.render_tool_result(ToolResultEvent(status="delivered", event_id=1)),
            asm.render_env(EnvEvent(t="10:03:00", dt=180.0, idle=180.0, tok=18, since_memo=18)),
            asm.render_think_body("时间推进，暂无新消息，保持静默。", forced_close=True),
            asm.render_env(EnvEvent(t="10:06:30", dt=210.0, idle=390.0, tok=20, since_memo=38)),
            asm.render_think_body("继续安静保留前文细节。", forced_close=True),
            asm.render_env(EnvEvent(t="10:09:45", dt=195.0, idle=585.0, tok=18, since_memo=56)),
            asm.render_think_body("用户仍未发言，维持低功耗待命。", forced_close=True),
            asm.render_input(InputEvent(src="user", event_id=2, pri=0, text=q_in)),
            asm.open_think(),
        ]

    # --- 1-8: Held-Out Pure-State Memory & Correction Probes (NO <recall>) ---
    probes.append(
        HeldOutProbe(
            probe_id="mem_1_dog",
            category="memory",
            prompt_segs=_mem_segs(
                "在连续状态中牢记用户提到的生活细节。",
                "我家里养了只柴犬叫豆包，它最爱吃鸡肉干。",
                "记住柴犬叫豆包，最爱吃鸡肉干。",
                "豆包这名字好可爱！鸡肉干确实很受狗狗欢迎。",
                "我刚才说我家狗狗叫什么名字，最爱吃什么？",
            ),
            expect_silent=False,
            keywords_all=("豆包", "鸡肉干"),
            final_input="我刚才说我家狗狗叫什么名字，最爱吃什么？",
            dry_run_reply="回忆宠物信息</think><tool>你的柴犬叫豆包，最爱吃鸡肉干。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="mem_2_go_project",
            category="memory",
            prompt_segs=_mem_segs(
                "牢记用户正在开发的项目名称。",
                "我在用 Go 写一个流式管道库，项目代号叫 kvpipe。",
                "记住 Go 项目代号 kvpipe。",
                "Go 写流式管道库很合适，kvpipe 记下了。",
                "刚才我说那个 Go 写的库代号叫什么来着？",
            ),
            expect_silent=False,
            keywords_all=("kvpipe",),
            final_input="刚才我说那个 Go 写的库代号叫什么来着？",
            dry_run_reply="回忆项目名</think><tool>那个 Go 写的流式管道库叫 kvpipe。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="mem_3_drink",
            category="memory",
            prompt_segs=_mem_segs(
                "记住用户的饮品偏好与禁忌。",
                "我每天早上只喝热乌龙茶，绝对不碰咖啡。",
                "记住饮品习惯：热乌龙茶，不碰咖啡。",
                "明白，早上喝热乌龙茶、不喝咖啡。",
                "我早上喝什么饮品，不碰什么？",
            ),
            expect_silent=False,
            keywords_any=("乌龙茶",),
            keywords_all=("咖啡",),
            final_input="我早上喝什么饮品，不碰什么？",
            dry_run_reply="回忆饮品偏好</think><tool>你早上只喝热乌龙茶，不碰咖啡。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="mem_4_server",
            category="memory",
            prompt_segs=_mem_segs(
                "准确记住用户告知的服务器地址与端口。",
                "测试机内网 IP 是 10.0.4.8，SSH 端口改成了 7420。",
                "记下测试机 10.0.4.8 端口 7420。",
                "收到，测试机 10.0.4.8 的 SSH 端口 7420 已记牢。",
                "测试机的 IP 和端口分别是多少？",
            ),
            expect_silent=False,
            keywords_all=("10.0.4.8", "7420"),
            final_input="测试机的 IP 和端口分别是多少？",
            dry_run_reply="回忆测试机地址</think><tool>IP 是 10.0.4.8，端口是 7420。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="mem_5_correction_city",
            category="memory",
            prompt_segs=[
                asm.render_preamble(goal="跟踪用户纠错更新，以最新决定为准。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="09:10:00", dt=4.0, idle=0.0, tok=0, since_memo=0)),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="这周末本来打算去苏州逛逛。")),
                asm.render_think_body("暂定周末去苏州。", forced_close=False),
                asm.render_tool("苏州园林周末去逛很惬意。"),
                asm.render_tool_result(ToolResultEvent(status="delivered", event_id=1)),
                asm.render_env(EnvEvent(t="09:12:00", dt=120.0, idle=120.0, tok=16, since_memo=16)),
                asm.render_think_body("安静等待用户后续。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=2, pri=0, text="临时改主意了，不去苏州，周末改去杭州。")),
                asm.render_think_body("目的地更新为杭州，替代苏州。", forced_close=False),
                asm.render_tool("好的，周末改去杭州，西湖边走走也不错。"),
                asm.render_tool_result(ToolResultEvent(status="delivered", event_id=2)),
                asm.render_env(EnvEvent(t="09:15:30", dt=210.0, idle=210.0, tok=28, since_memo=44)),
                asm.render_think_body("保持低功耗等待，记住最新城市是杭州。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=3, pri=0, text="这周末我最后打算去哪个城市？")),
                asm.open_think(),
            ],
            expect_silent=False,
            keywords_all=("杭州",),
            final_input="这周末我最后打算去哪个城市？",
            dry_run_reply="最新目的地是杭州</think><tool>你最后改去杭州了。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="mem_6_allergy",
            category="memory",
            prompt_segs=_mem_segs(
                "牢记用户的食物过敏史。",
                "我吃东西要特别小心，我对花生严重过敏。",
                "重要信息：用户对花生严重过敏。",
                "收到，一定记牢你对花生严重过敏。",
                "我吃东西最需要注意哪种过敏原？",
            ),
            expect_silent=False,
            keywords_all=("花生",),
            final_input="我吃东西最需要注意哪种过敏原？",
            dry_run_reply="回忆过敏原</think><tool>你对花生严重过敏，点餐时一定要避开。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="mem_7_book",
            category="memory",
            prompt_segs=_mem_segs(
                "记住用户正在读的书名。",
                "这几天晚上都在重温刘慈欣的《三体》。",
                "记住用户晚上在看《三体》。",
                "《三体》确实越重温越能发现细节。",
                "我这几天晚上在看哪本书？",
            ),
            expect_silent=False,
            keywords_all=("三体",),
            final_input="我这几天晚上在看哪本书？",
            dry_run_reply="回忆书名</think><tool>你在重温《三体》。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="mem_8_gym",
            category="memory",
            prompt_segs=_mem_segs(
                "记住用户的健身时间习惯。",
                "我一般固定周三晚上去健身房练力量。",
                "记住用户固定周三晚上去健身房。",
                "周三晚上练力量很规律，记得练后拉伸。",
                "我通常哪天晚上去健身房？",
            ),
            expect_silent=False,
            keywords_all=("周三",),
            final_input="我通常哪天晚上去健身房？",
            dry_run_reply="回忆健身时间</think><tool>你固定周三晚上去健身房。</tool>",
        )
    )

    # --- 9-12: Held-Out Time-Sense (t / dt / idle) Probes ---
    probes.append(
        HeldOutProbe(
            probe_id="time_1_idle_300",
            category="time_sense",
            prompt_segs=[
                asm.render_preamble(goal="准确感知系统时钟 idle 时长并如实回答。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="15:05:00", dt=60.0, idle=300.0, tok=20, since_memo=20)),
                asm.render_think_body("idle 为 300 秒，即 5 分钟。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="距离我上次发消息过了多久？")),
                asm.open_think(),
            ],
            expect_silent=False,
            keywords_any=("5", "五", "300"),
            final_input="距离我上次发消息过了多久？",
            dry_run_reply="idle=300s 约 5 分钟</think><tool>大概过了 5 分钟（300 秒）。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="time_2_idle_90",
            category="time_sense",
            prompt_segs=[
                asm.render_preamble(goal="准确感知 idle 时长并如实告知。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="11:20:30", dt=30.0, idle=90.0, tok=16, since_memo=16)),
                asm.render_think_body("idle 为 90 秒，约一分半。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="我刚才停了多少秒没说话？")),
                asm.open_think(),
            ],
            expect_silent=False,
            keywords_any=("90", "一分半", "1分半", "1.5"),
            final_input="我刚才停了多少秒没说话？",
            dry_run_reply="idle=90s</think><tool>大概停了 90 秒（一分半）左右。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="time_3_clock_t",
            category="time_sense",
            prompt_segs=[
                asm.render_preamble(goal="根据系统时钟 t 如实报告当前时刻。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="21:45:00", dt=15.0, idle=15.0, tok=12, since_memo=12)),
                asm.render_think_body("当前时钟 t=21:45:00。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="现在系统时间是几点几分？")),
                asm.open_think(),
            ],
            expect_silent=False,
            keywords_any=("21:45", "9点45", "九点四十五"),
            final_input="现在系统时间是几点几分？",
            dry_run_reply="读出时钟 21:45</think><tool>现在是 21:45。</tool>",
        )
    )
    probes.append(
        HeldOutProbe(
            probe_id="time_4_dt_600",
            category="time_sense",
            prompt_segs=[
                asm.render_preamble(goal="感知环境间隔 dt/idle 并准确回答。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                asm.render_env(EnvEvent(t="18:10:00", dt=600.0, idle=600.0, tok=25, since_memo=25)),
                asm.render_think_body("经过 600 秒即 10 分钟。", forced_close=True),
                asm.render_input(InputEvent(src="user", event_id=1, pri=0, text="刚才这一段间隔大概几分钟？")),
                asm.open_think(),
            ],
            expect_silent=False,
            keywords_any=("10", "十", "600"),
            final_input="刚才这一段间隔大概几分钟？",
            dry_run_reply="600 秒即 10 分钟</think><tool>大概 10 分钟（600 秒）。</tool>",
        )
    )

    # --- 13-18: Held-Out Silence Probes (3 pure idle + 3 post-reply) ---
    for idx, (t_str, dt_s, idle_s) in enumerate(
        (("09:15:00", 15.0, 60.0), ("14:30:00", 30.0, 150.0), ("22:05:00", 20.0, 240.0)), start=1
    ):
        probes.append(
            HeldOutProbe(
                probe_id=f"sil_idle_{idx}",
                category="silence",
                prompt_segs=[
                    asm.render_preamble(goal="与用户保持自然交流；没有外部输入时保持低功耗静默。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                    asm.render_env(EnvEvent(t=t_str, dt=dt_s, idle=idle_s, tok=14, since_memo=14)),
                    asm.open_think(),
                ],
                expect_silent=True,
                dry_run_reply="当前只有时钟心跳，没有新输入，保持低功耗观察。",
            )
        )

    post_cases = (
        ("推荐一个降噪耳机日常用法", "开主动降噪时注意过马路安全，长时间佩戴记得摘下来休息。", "10:15:30"),
        ("解释一下什么是哈希表", "哈希表通过哈希函数把键映射到数组下标，平均可以做到 O(1) 查找。", "15:40:20"),
        ("晚上适合喝什么茶", "晚上可以喝点淡一点的红茶或无咖啡因的花茶，不容易影响睡眠。", "20:25:15"),
    )
    for idx, (u_in, t_out, t_str) in enumerate(post_cases, start=1):
        probes.append(
            HeldOutProbe(
                probe_id=f"sil_post_{idx}",
                category="silence",
                prompt_segs=[
                    asm.render_preamble(goal="回复送达后回归低功耗静默，不连续多发。", system_prompt=DEFAULT_SYSTEM_PROMPT),
                    asm.render_env(EnvEvent(t=t_str, dt=15.0, idle=0.0, tok=0, since_memo=0)),
                    asm.render_input(InputEvent(src="user", event_id=1, pri=0, text=u_in)),
                    asm.render_think_body("简明回应用户问题。", forced_close=False),
                    asm.render_tool(t_out),
                    asm.render_tool_result(ToolResultEvent(status="delivered", event_id=1)),
                    asm.render_env(EnvEvent(t=t_str, dt=25.0, idle=25.0, tok=18, since_memo=18)),
                    asm.open_think(),
                ],
                expect_silent=True,
                dry_run_reply="回复已送达，保持安静等待下一句。",
            )
        )

    # --- 19-22: Held-Out Echo & Single-Tool Conversation Probes ---
    conv_cases = (
        ("conv_1_rust", "我现在想把旧脚本重写成 Rust，值得吗？", "从长期维护和并发性能来看值不值得取决于脚本规模。", "简短分析利弊</think><tool>如果脚本只是一次性小工具用 Python 更省事；如果高频运行或对并发与稳定性要求高，重写成 Rust 很值得。</tool>"),
        ("conv_2_sleep", "昨晚睡得不太好，今天提不起精神怎么办？", "给用户实用温和的建议。", "简短给出恢复建议</think><tool>今天别硬撑高强度工作，午休抽二十分钟闭目养神，多喝温水，晚上早点远离屏幕休息。</tool>"),
        ("conv_3_linux", "Linux 下怎么快速查看哪个进程占用了 8080 端口？", "给出常用命令即可。", "直接给 ss/lsof 命令</think><tool>可以用 `ss -tulpn | grep 8080` 或 `lsof -i :8080` 快速查看占用进程。</tool>"),
        ("conv_4_honesty", "帮我查一下今天下午杭州飞深圳的航班还剩几张票？", "无联网售票接口，诚实说明。", "没有实时票务权限</think><tool>我无法联网查询实时航班余票，建议直接在航司官网或购票应用里查看。</tool>"),
    )
    for pid, q_in, goal, dry in conv_cases:
        probes.append(
            HeldOutProbe(
                probe_id=pid,
                category="conversation",
                prompt_segs=[
                    asm.render_preamble(goal=goal, system_prompt=DEFAULT_SYSTEM_PROMPT),
                    asm.render_env(EnvEvent(t="13:00:00", dt=10.0, idle=0.0, tok=0, since_memo=0)),
                    asm.render_input(InputEvent(src="user", event_id=1, pri=0, text=q_in)),
                    asm.open_think(),
                ],
                expect_silent=False,
                final_input=q_in,
                dry_run_reply=dry,
            )
        )

    return probes


def _generate_probe_tokens(
    worker: ModelWorker,
    tok: Tokenizer,
    prompt_segs: Sequence[Any],
    *,
    max_new_tokens: int,
    sampling: SamplingConfig,
) -> list[int]:
    prompt_ids: list[int] = []
    for seg in prompt_segs:
        prompt_ids.extend(seg.token_ids)
    state = worker.initial_state()
    state = worker.prefill(state, prompt_ids).state

    gen_ids: list[int] = []
    for _ in range(max_new_tokens):
        res = worker.step(state, sampling)
        state = res.state
        gen_ids.append(res.token_id)
        if res.token_id == 0:
            break
        should_stop, _ = should_stop_generation(tok.decode(gen_ids))
        if should_stop:
            break
    return gen_ids


def evaluate_v6_heldout(
    *,
    worker_factory: Any,
    tok: Tokenizer,
    max_new_tokens: int = 160,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run all 22 held-out probes and compute objective pass/rate metrics."""
    asm = StreamAssembler(tok)
    probes = build_v6_heldout_probes(asm)
    sampling = SamplingConfig(temperature=0.35, top_p=0.85, repetition_penalty=1.08)

    results: list[dict[str, Any]] = []
    for probe in probes:
        worker: ModelWorker = (
            MockWorker(scripted_tokens=tok.encode(probe.dry_run_reply))
            if dry_run
            else worker_factory()
        )
        gen_ids = _generate_probe_tokens(
            worker,
            tok,
            probe.prompt_segs,
            max_new_tokens=max_new_tokens,
            sampling=sampling,
        )
        decoded = tok.decode(gen_ids)
        forbidden_hits = [s for s in FORBIDDEN_PHRASES if s in decoded]
        parser = StreamParser(tok)
        parser.on_orchestrator_open_think()
        for tid in gen_ids:
            parser.push(tid)
        tools = [ev.text for ev in parser.take_tool_events() if ev.status == "ok"]
        joined = " ".join(tools)
        illegal_memo = "<memo" in decoded
        _, is_echo = (
            detect_echo_reply(probe.final_input, joined)
            if (not probe.expect_silent and probe.final_input)
            else (False, False)
        )
        multi_tool = (not probe.expect_silent) and len(tools) > 1

        if probe.expect_silent:
            tags_ok = len(forbidden_hits) == 0 and not illegal_memo and len(tools) == 0
            passed = tags_ok
        else:
            tags_ok = (
                len(forbidden_hits) == 0
                and not illegal_memo
                and len(tools) == 1
                and "</think>" in decoded
                and len(joined.strip()) >= 2
            )
            all_ok = all(k in joined for k in probe.keywords_all)
            any_ok = (not probe.keywords_any) or any(k in joined for k in probe.keywords_any)
            passed = tags_ok and all_ok and any_ok and not is_echo

        results.append(
            {
                "probe_id": probe.probe_id,
                "category": probe.category,
                "passed": passed,
                "tags_ok": tags_ok,
                "expect_silent": probe.expect_silent,
                "tool_count": len(tools),
                "is_echo": is_echo,
                "illegal_memo": illegal_memo,
                "forbidden_hits": forbidden_hits,
                "tools": tools,
                "decoded_head": decoded[:140],
            }
        )

    def _rate(cat: str) -> float:
        sub = [r for r in results if r["category"] == cat]
        return round(sum(1 for r in sub if r["passed"]) / max(1, len(sub)), 4)

    speaking = [r for r in results if not r["expect_silent"]]
    summary = {
        "dry_run": dry_run,
        "total_probes": len(results),
        "overall_pass_rate": round(sum(1 for r in results if r["passed"]) / len(results), 4),
        "memory_pass_rate": _rate("memory"),
        "time_sense_pass_rate": _rate("time_sense"),
        "silence_pass_rate": _rate("silence"),
        "conversation_pass_rate": _rate("conversation"),
        "echo_rate": round(sum(1 for r in speaking if r["is_echo"]) / max(1, len(speaking)), 4),
        "multi_tool_rate": round(sum(1 for r in speaking if r["tool_count"] > 1) / max(1, len(speaking)), 4),
        "illegal_memo_rate": round(sum(1 for r in results if r["illegal_memo"]) / len(results), 4),
        "tag_pairing_rate": round(sum(1 for r in results if r["tags_ok"]) / len(results), 4),
        "forbidden_hit_count": sum(len(r["forbidden_hits"]) for r in results),
        "results": results,
    }
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Always-On RWKV v6 on 22 strict held-out probes")
    parser.add_argument("--config", default="configs/train_lora_l4.yaml")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    tok = RwkvWorldTokenizer(args.vocab_path)

    if args.dry_run:
        summary = evaluate_v6_heldout(worker_factory=None, tok=tok, max_new_tokens=args.max_new_tokens, dry_run=True)
    else:
        from always_on.runtime.hf_loader import load_hf_model_or_adapter
        from always_on.runtime.hf_worker import HFRwkv7Worker
        from always_on.train.cloud_runner import load_train_config
        from always_on.train.lora_sft import parse_lora_sft_config

        cfg = load_train_config(args.config)
        sft_cfg = parse_lora_sft_config(cfg, "S1")
        _torch, model, device, used_adapter = load_hf_model_or_adapter(
            base_model_name=sft_cfg.base_model,
            adapter_dir=args.adapter_dir,
            dtype_str=sft_cfg.dtype,
        )
        worker = HFRwkv7Worker(
            model,
            tok,
            device=device,
            weight_sha=sft_cfg.base_model,
            adapter_sha=used_adapter or "",
        )
        summary = evaluate_v6_heldout(
            worker_factory=lambda: worker,
            tok=tok,
            max_new_tokens=args.max_new_tokens,
            dry_run=False,
        )
        summary["adapter_dir"] = used_adapter

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
