"""Tests for offline SleepReplayer and 20-scenario full ReactiveBench suite."""

from pathlib import Path

from always_on.cli import main
from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.eval.scenarios import run_full_bench
from always_on.memory import EpisodicLog, MemoStore, SleepReplayer
from always_on.runtime.worker import MockWorker


def test_sleep_replayer_consolidates_without_external_output(tmp_path: Path) -> None:
    tok = Utf8ByteTokenizer()
    worker = MockWorker(
        scripted_tokens=tok.encode(
            "<tool>不应发出的外部输出</tool><memo>\n目标: 对话\n进展: 完成睡眠整理\n待办: 跟进\n用户: 偏好简洁\n</memo>"
        )
    )
    asm = StreamAssembler(tokenizer=tok)
    ep = EpisodicLog(tmp_path / "ep.jsonl")
    ep.append(timestamp="09:00:00", kind="input", speaker="user", text="今天要交报告", surprise=3.0, z_score=2.5)
    memo_store = MemoStore()

    replayer = SleepReplayer(idle_sleep_s=300.0, max_episodes=8, max_gen_tokens=200)
    assert replayer.is_sleep_due(100.0) is False
    assert replayer.is_sleep_due(300.0) is True

    rep = replayer.run_sleep_replay(
        worker=worker,
        assembler=asm,
        goal="保持对话",
        memory_log=ep,
        memo_store=memo_store,
    )
    assert rep.replayed_episodes == 1
    assert rep.memo_updated is True
    assert rep.parsed_memo["进展"] == "完成睡眠整理"
    assert memo_store.latest["用户"] == "偏好简洁"


def test_full_20_scenario_bench_and_cli_full_suite() -> None:
    results = run_full_bench()
    assert len(results) == 5
    assert all(r.passed is True for r in results)
    assert main(["bench", "--suite", "full"]) == 0
