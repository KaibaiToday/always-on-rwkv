"""Launch an interactive Gradio web UI for Always-On RWKV (Colab --share or local)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import inspect
import json
from pathlib import Path
import tempfile
from typing import Sequence

from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.hf_worker import HFRwkv7Worker
from always_on.runtime.live_demo import AlwaysOnLiveRuntime
from always_on.runtime.web_demo import (
    AlwaysOnDemoEngine,
    _load_hf_demo_model,
    build_hf_stream_generate_fn,
)
from always_on.runtime.worker import MockWorker


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Gradio web UI for Always-On RWKV")
    parser.add_argument("--config", default="configs/train_lora_l4.yaml")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--log-dir", default="logs/gradio_demo")
    parser.add_argument("--goal", default="与用户保持自然对话；记住他关心的事；不确定时诚实说明。")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--mode", choices=["always-on", "turn-based"], default="always-on")
    parser.add_argument("--env-period", type=float, default=15.0)
    parser.add_argument("--snapshot-period", type=float, default=30.0)
    parser.add_argument("--enable-recall", action="store_true")
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    tok = RwkvWorldTokenizer(args.vocab_path)

    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            if args.mode == "always-on":
                worker = MockWorker(
                    scripted_tokens=tok.encode("思考中。</think><tool>你好！常驻态已启动。</tool>")
                )
                rt = AlwaysOnLiveRuntime(
                    worker=worker,
                    tokenizer=tok,
                    log_dir=tmp,
                    goal=args.goal,
                    env_period_s=args.env_period,
                    snapshot_period_s=args.snapshot_period,
                    enable_recall=args.enable_recall,
                )
                rt.boot()
                for _ in range(4):
                    rt.step_once()
                rt.submit_user_message("今天下午三点提醒我开会")
                for _ in range(16):
                    rt.step_once()
                print(json.dumps({"dry_run": True, "mode": "always-on", **rt.ui_snapshot()}, ensure_ascii=False, indent=2))
                return 0

            def _mock_gen(prompt_ids: list[int], max_new_tokens: int, temp: float, top_p: float) -> list[int]:
                return tok.encode("思考中，确认收到用户消息。</think><tool>你好！我已经记下你的安排。</tool>")

            engine = AlwaysOnDemoEngine(tokenizer=tok, generate_fn=_mock_gen, log_dir=tmp, goal=args.goal)
            r1 = engine.respond("今天下午三点提醒我开会")
            r2 = engine.respond("下午几点开会？")
            print(json.dumps({"dry_run": True, "mode": "turn-based", "turn1": asdict(r1), "turn2": asdict(r2)}, ensure_ascii=False, indent=2))
            return 0

    try:
        import gradio as gr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("Gradio is required for live UI. Install with `pip install gradio`.") from exc

    if args.mode == "always-on":
        _torch, model, device, base_model_name, used_adapter, _i3 = _load_hf_demo_model(
            train_config_path=args.config,
            adapter_dir=args.adapter_dir,
            tokenizer=tok,
            base_only=args.base_only,
        )
        worker = HFRwkv7Worker(
            model,
            tok,
            device=device,
            weight_sha=base_model_name,
            adapter_sha=used_adapter or "",
        )
        rt = AlwaysOnLiveRuntime(
            worker=worker,
            tokenizer=tok,
            log_dir=args.log_dir,
            goal=args.goal,
            env_period_s=args.env_period,
            snapshot_period_s=args.snapshot_period,
            enable_recall=args.enable_recall,
        )
        rt.boot()
        rt.start()
        try:
            _launch_always_on_ui(gr=gr, rt=rt, args=args, base_model_name=base_model_name, used_adapter=used_adapter)
        finally:
            rt.stop()
        return 0

    stream_fn, base_model_name, used_adapter = build_hf_stream_generate_fn(
        train_config_path=args.config,
        adapter_dir=args.adapter_dir,
        tokenizer=tok,
        base_only=args.base_only,
    )
    engine = AlwaysOnDemoEngine(
        tokenizer=tok,
        stream_generate_fn=stream_fn,
        log_dir=args.log_dir,
        goal=args.goal,
    )

    with gr.Blocks(title="Always-On RWKV Live Demo") as demo:
        gr.Markdown(
            f"# Always-On RWKV 1.5B 在线交互台\n"
            f"- **基座模型**：`{base_model_name}` | **LoRA 权重**：`{used_adapter or 'Base Only'}` | **I3 协议硬屏蔽**：`已启用`"
        )
        with gr.Row():
            with gr.Column(scale=3):
                chatbot_kwargs: dict[str, object] = {"label": "对话流 (<tool> 对外输出)", "height": 460}
                if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
                    chatbot_kwargs["type"] = "messages"
                chatbot = gr.Chatbot(**chatbot_kwargs)
                msg = gr.Textbox(
                    label="输入消息",
                    placeholder="例如：今天下午三点提醒我开会 / 明天上海会下雨吗？",
                    lines=2,
                )
                with gr.Row():
                    send_btn = gr.Button("发送", variant="primary")
                    clear_btn = gr.Button("清空对话（保留情景记忆）")
                with gr.Row():
                    temp_slider = gr.Slider(0.1, 1.2, value=0.7, step=0.05, label="Temperature")
                    max_tok_slider = gr.Slider(48, 320, value=192, step=16, label="Max New Tokens")

            with gr.Column(scale=2):
                goal_box = gr.Textbox(label="<|goal|> 当前长期目标", value=args.goal, lines=2)
                think_box = gr.Textbox(label="<think> 本轮内心独白", lines=6, interactive=False)
                recall_box = gr.Textbox(label="<recall> 本轮召回命中", lines=4, interactive=False)
                memory_md = gr.Markdown(label="L1 情景记忆库", value=engine.memory_markdown())
                status_box = gr.Textbox(label="运行遥测与 I3 校验", lines=2, interactive=False)

        with gr.Row():
            raw_stream_box = gr.Textbox(
                label="完整原始 Token 流 (Full Raw Token Stream: Prompt + 所有历史输出)",
                value=engine.full_stream_text(),
                lines=12,
                max_lines=24,
                interactive=False,
            )

        with gr.Row():
            engine_log_box = gr.Textbox(
                label="引擎工作日志 (Engine Working Log)",
                value=engine.logs_text(),
                lines=10,
                max_lines=20,
                interactive=False,
            )

        def _on_submit(
            user_text: str,
            chat_history: list[dict[str, str]] | None,
            goal_text: str,
            temperature: float,
            max_tokens: int,
        ):
            history = list(chat_history or [])
            if not user_text.strip():
                yield (
                    history,
                    "",
                    "",
                    engine.full_stream_text(),
                    "",
                    engine.memory_markdown(),
                    "请输入消息。",
                    engine.logs_text(),
                )
                return

            clean_text = user_text.strip()
            history.append({"role": "user", "content": clean_text})
            history.append({"role": "assistant", "content": "…"})

            for chunk in engine.respond_stream(
                clean_text,
                goal=goal_text,
                max_new_tokens=int(max_tokens),
                temperature=float(temperature),
            ):
                recall_str = (
                    "\n".join(chunk.recalled_items)
                    if chunk.recalled_items
                    else "（本轮未命中历史情景记忆）"
                )
                if chunk.tool_reply:
                    history[-1] = {"role": "assistant", "content": chunk.tool_reply}
                elif not chunk.is_final:
                    history[-1] = {"role": "assistant", "content": "（思考中…）"}

                if chunk.is_final:
                    i3_ok = "PASS" if not chunk.forbidden_hits else f"HIT: {chunk.forbidden_hits}"
                    status_str = (
                        f"耗时 {chunk.latency_s:.2f}s | 生成 {chunk.generated_tokens} tokens | "
                        f"I3={i3_ok} | 情景记忆总数={chunk.episode_count}"
                    )
                else:
                    status_str = (
                        f"流式生成中… {chunk.generated_tokens} tokens | "
                        f"已耗时 {chunk.latency_s:.2f}s"
                    )

                yield (
                    list(history),
                    "",
                    chunk.think_text,
                    chunk.full_stream_text,
                    recall_str,
                    engine.memory_markdown(),
                    status_str,
                    engine.logs_text(),
                )

        def _on_clear(goal_text: str):
            engine.reset(goal=goal_text)
            return (
                [],
                "",
                engine.full_stream_text(),
                "",
                engine.memory_markdown(),
                "已重置多轮上下文，情景记忆已保留。",
                engine.logs_text(),
            )

        outputs = [
            chatbot,
            msg,
            think_box,
            raw_stream_box,
            recall_box,
            memory_md,
            status_box,
            engine_log_box,
        ]
        send_btn.click(_on_submit, [msg, chatbot, goal_box, temp_slider, max_tok_slider], outputs)
        msg.submit(_on_submit, [msg, chatbot, goal_box, temp_slider, max_tok_slider], outputs)
        clear_btn.click(
            _on_clear,
            [goal_box],
            [chatbot, think_box, raw_stream_box, recall_box, memory_md, status_box, engine_log_box],
        )

    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


def _launch_always_on_ui(
    *,
    gr: object,
    rt: AlwaysOnLiveRuntime,
    args: argparse.Namespace,
    base_model_name: str,
    used_adapter: str | None,
) -> None:
    """Build and launch the true Always-On continuous-state Gradio UI."""
    with gr.Blocks(title="Always-On RWKV Live Runtime") as demo:
        gr.Markdown(
            f"# Always-On RWKV 1.5B 常驻连续状态台 (True Always-On Loop)\n"
            f"- **基座模型**：`{base_model_name}` | **LoRA 权重**：`{used_adapter or 'Base Only'}` | "
            f"**模式**：`单条连续 RWKV State 流 + 后台 <env> 心跳 ({args.env_period}s) + Token 边界抢占`"
        )
        with gr.Row():
            with gr.Column(scale=3):
                chatbot_kwargs: dict[str, object] = {"label": "对话流 (<tool> 主动/被动输出)", "height": 460}
                if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
                    chatbot_kwargs["type"] = "messages"
                chatbot = gr.Chatbot(**chatbot_kwargs)
                msg = gr.Textbox(
                    label="输入消息（随时发送，将在下一个 Token 边界抢占注入 <input>）",
                    placeholder="例如：今天晚上八点提醒我吃药 / 你现在在想什么？",
                    lines=2,
                )
                with gr.Row():
                    send_btn = gr.Button("发送 (<input> 抢占)", variant="primary")
                    toggle_btn = gr.Button("暂停 / 继续常驻循环")
                    env_btn = gr.Button("手动注入 <env> 心跳")
                    clear_btn = gr.Button("重置常驻状态（保留记忆）")
                    refresh_btn = gr.Button("刷新状态")
                temp_slider = gr.Slider(0.1, 1.2, value=0.7, step=0.05, label="Temperature")

            with gr.Column(scale=2):
                goal_box = gr.Textbox(label="<|goal|> 当前长期目标", value=args.goal, lines=2)
                think_box = gr.Textbox(
                    label="<think> 累积思维流 (Thought Stream)",
                    lines=8,
                    max_lines=18,
                    interactive=False,
                )
                recall_box = gr.Textbox(label="<recall> 最近召回命中", lines=4, interactive=False)
                memory_md = gr.Markdown(label="L1 情景记忆库", value=rt.memory_markdown())
                status_box = gr.Textbox(label="常驻状态与免疫遥测", lines=2, interactive=False)

        with gr.Row():
            raw_stream_box = gr.Textbox(
                label="完整连续原始 Token 流 (Single Continuous RWKV State Stream)",
                value=rt.raw_stream_text(),
                lines=14,
                max_lines=26,
                interactive=False,
            )

        with gr.Row():
            engine_log_box = gr.Textbox(
                label="引擎工作日志 (Engine Working Log)",
                value=rt.logs_text(),
                lines=10,
                max_lines=20,
                interactive=False,
            )

        def _snap_tuple():
            s = rt.ui_snapshot()
            return (
                s["chat_history"],
                s["think_text"],
                s["raw_stream"],
                s["recall_text"],
                s["memory_md"],
                s["status_str"],
                s["logs_text"],
            )

        def _on_submit(user_text: str):
            if user_text.strip():
                rt.submit_user_message(user_text.strip())
            return ("", *_snap_tuple())

        def _on_toggle():
            rt.toggle()
            return _snap_tuple()

        def _on_env():
            rt.inject_env_now()
            return _snap_tuple()

        def _on_clear(goal_text: str):
            rt.reset(goal=goal_text)
            return _snap_tuple()

        def _on_temp_change(temp_val: float):
            rt.update_sampling(float(temp_val))

        refresh_outputs = [
            chatbot,
            think_box,
            raw_stream_box,
            recall_box,
            memory_md,
            status_box,
            engine_log_box,
        ]
        send_btn.click(_on_submit, [msg], [msg, *refresh_outputs])
        msg.submit(_on_submit, [msg], [msg, *refresh_outputs])
        toggle_btn.click(_on_toggle, None, refresh_outputs)
        env_btn.click(_on_env, None, refresh_outputs)
        clear_btn.click(_on_clear, [goal_box], refresh_outputs)
        refresh_btn.click(_snap_tuple, None, refresh_outputs)
        temp_slider.change(_on_temp_change, [temp_slider], None)

        if hasattr(gr, "Timer"):
            timer = gr.Timer(0.3)
            timer.tick(_snap_tuple, None, refresh_outputs)

    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    raise SystemExit(main())
