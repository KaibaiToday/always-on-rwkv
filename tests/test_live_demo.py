"""Tests for AlwaysOnLiveRuntime (true Always-On continuous RWKV state) and CLI dry-run."""

from __future__ import annotations

from pathlib import Path
import re
import time

from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.live_demo import AlwaysOnLiveRuntime
from always_on.runtime.worker import MockWorker
from scripts import serve_gradio_demo

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_always_on_live_runtime_autonomous_ticks_and_preemption(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    # First tokens: varied autonomous thinking; then after preemption: </think><tool>...</tool>
    scripted = tok.encode(
        "正在安静思考当前环境与时间变化，观察周围状态并等待。继续留意周围动静与时间流逝，保持冷静。"
    ) + tok.encode("收到抢占。</think><tool>已记住！</tool>")
    worker = MockWorker(scripted_tokens=scripted)

    rt = AlwaysOnLiveRuntime(
        worker=worker,
        tokenizer=tok,
        log_dir=tmp_path,
        env_period_s=0.08,
        snapshot_period_s=0.08,
        step_sleep_s=0.005,
        adaptive_cadence=False,
    )
    rt.boot()
    initial_stream = rt.raw_stream_text()
    assert "<|system|>" in initial_stream
    assert "<|goal|>" in initial_stream
    assert "<env " in initial_stream
    assert initial_stream.endswith("<think>")

    # Run autonomously without user input until at least 1 <env> tick fires
    rt.start()
    env_deadline = time.time() + 1.0
    while rt.env_ticks < 1 and time.time() < env_deadline:
        time.sleep(0.01)
    snap_idle = rt.ui_snapshot()
    assert snap_idle["running"] is True
    assert rt.executive.state.step > 0
    assert rt.env_ticks >= 1

    # Pause & resume check
    assert rt.toggle() is False
    assert rt.toggle() is True

    # Submit user input to preempt at token boundary
    rt.submit_user_message("测试抢占")
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if rt.tool_delivered_count >= 1:
            break
        time.sleep(0.02)

    rt.stop()

    snap = rt.ui_snapshot()
    assert rt.preempt_count >= 1
    assert rt.tool_delivered_count >= 1
    assert any(m["role"] == "user" and m["content"] == "测试抢占" for m in snap["chat_history"])
    assert any(m["role"] == "assistant" and "已记住" in m["content"] for m in snap["chat_history"])
    assert "<input " in snap["raw_stream"]
    assert "<recall " not in snap["raw_stream"]
    assert snap["recall_text"] == "（<recall> 检索已禁用）"
    assert "<|system|>" not in snap["think_text"]
    joined_thoughts = re.sub(r"── \[[^\n]+\] ──\n?", "", snap["think_text"]).replace("\n", "")
    assert "正在安静思考" in joined_thoughts
    assert "收到抢占" in joined_thoughts
    assert "[input]" in snap["think_text"]
    assert "[PREEMPT]" in snap["logs_text"]
    assert "[TOOL_OUT]" in snap["logs_text"]

    # Manual env injection and reset
    rt.inject_env_now()
    assert "manual_ping" in rt.raw_stream_text()
    rt.reset(goal="新目标")
    assert "新目标" in rt.raw_stream_text()


def test_serve_gradio_demo_always_on_dry_run() -> None:
    rc = serve_gradio_demo.main(["--vocab-path", str(VOCAB), "--mode", "always-on", "--dry-run"])
    assert rc == 0


def test_live_runtime_unthrottled_active_and_tool_vs_idle_cadence(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)
    # Long <think> followed by <tool>
    scripted = tok.encode("思考中。" * 20 + "</think><tool>测试全速工具输出。</tool>")
    worker = MockWorker(scripted_tokens=scripted)

    rt = AlwaysOnLiveRuntime(
        worker=worker,
        tokenizer=tok,
        log_dir=tmp_path,
        env_period_s=60.0,
        snapshot_period_s=30.0,
        step_sleep_s=0.002,
        adaptive_cadence=True,
        think_hz=12.0,
        think_hz_idle=2.5,
        idle_threshold_s=20.0,
    )
    rt.boot()
    # Active right after boot: status reports 全速活跃
    snap_active = rt.ui_snapshot()
    assert "节律=全速活跃" in snap_active["status_str"]

    # Force idle state by pushing last_input_ts back > idle_threshold_s
    rt.env_agg.last_input_ts = time.time() - 30.0
    snap_idle = rt.ui_snapshot()
    assert "节律=低功耗独白 2.5Hz" in snap_idle["status_str"]

    # Inside <tool> atomic segment even when idle, cadence switches back to 全速活跃
    for tid in tok.encode("</think><tool>正在输出"):
        rt.parser.push(tid)
    assert rt.parser.in_atomic_segment() is True
    snap_tool = rt.ui_snapshot()
    assert "节律=全速活跃" in snap_tool["status_str"]
