"""Tests for InteractiveSession controller and CLI chat subcommand."""

import json
from pathlib import Path

from always_on.app import build_runtime
from always_on.cli import main
from always_on.runtime.session import InteractiveSession

ROOT = Path(__file__).resolve().parents[1]


async def test_interactive_session_async_and_slash_commands(tmp_path: Path) -> None:
    script = "思考</think><tool>在的。</tool><memo>\n目标: 测试\n进展: 完成\n待办: 无\n用户: 简洁\n</memo>"
    bundle = build_runtime(
        ROOT / "configs" / "local_dev.yaml",
        backend_override="mock",
        scripted_text=script,
        log_dir=tmp_path / "sess_logs",
    )
    sess = InteractiveSession(bundle)
    sess.boot(goal="测试交互会话", now=0.0)

    # Normal text goes to InputBus, not commands
    r_msg = sess.submit_user_text("在吗")
    assert r_msg.is_command is False
    assert bundle.executive.bus.size == 1

    outs = await sess.step_loop(max_steps=120, dt_s=0.01)
    assert outs == ["在的。"]

    # /status
    r_status = sess.submit_user_text("/status")
    assert r_status.is_command is True
    status_data = json.loads(r_status.output)
    assert status_data["step"] > 0

    # /memo
    r_memo = sess.submit_user_text("/memo")
    memo_data = json.loads(r_memo.output)
    assert memo_data["目标"] == "测试"

    # /recall
    bundle.memory_log.append(
        timestamp="09:00:00", kind="input", speaker="user", text="今天交报告", surprise=3.0, z_score=2.5
    )
    r_recall = sess.submit_user_text("/recall 报告")
    hits = json.loads(r_recall.output)
    assert len(hits) == 1
    assert "今天交报告" in hits[0]

    # /sleep
    r_sleep = sess.submit_user_text("/sleep")
    sleep_data = json.loads(r_sleep.output)
    assert sleep_data["replayed"] == 1

    # /quit stops loop early
    r_quit = sess.submit_user_text("/quit")
    assert r_quit.should_quit is True
    assert await sess.step_loop(max_steps=10) == []


def test_cli_chat_subcommand(tmp_path: Path) -> None:
    rc = main(
        [
            "chat",
            "--config",
            str(ROOT / "configs" / "local_dev.yaml"),
            "--backend",
            "mock",
            "--steps-per-input",
            "40",
            "--log-dir",
            str(tmp_path / "cli_chat"),
            "--inputs",
            "在吗",
            "/status",
            "/memo",
            "/quit",
        ]
    )
    assert rc == 0
