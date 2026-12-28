"""Tests for AlwaysOnDemoEngine and scripts.serve_gradio_demo (--dry-run)."""

from __future__ import annotations

from pathlib import Path

from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.web_demo import AlwaysOnDemoEngine
from scripts import serve_gradio_demo

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_always_on_demo_engine_two_turns_with_recall(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)

    def _mock_gen(prompt_ids: list[int], max_new: int, temp: float, top_p: float) -> list[int]:
        prompt_text = tok.decode(prompt_ids)
        if "<recall " in prompt_text:
            return tok.encode("命中情景记忆。</think><tool>你今天下午三点要开会。</tool>")
        return tok.encode("记下开会时间。</think><tool>好的，下午三点提醒你。</tool>")

    engine = AlwaysOnDemoEngine(tokenizer=tok, generate_fn=_mock_gen, log_dir=tmp_path)
    r1 = engine.respond("今天下午三点开会")
    assert r1.tool_reply == "好的，下午三点提醒你。"
    assert r1.think_text == "记下开会时间。"
    assert r1.forbidden_hits == ()
    assert r1.episode_count == 1

    r2 = engine.respond("我今天下午几点开会？")
    assert len(r2.recalled_items) >= 1
    assert "开会" in r2.recalled_items[0]
    assert r2.tool_reply == "你今天下午三点要开会。"
    assert r2.episode_count == 2
    assert "Turn #1" in r2.full_stream_text
    assert "Turn #2" in r2.full_stream_text
    assert "<input " in r2.full_stream_text
    assert "<think>" in r2.full_stream_text
    assert "</think>" in r2.full_stream_text
    assert "好的，下午三点提醒你。" in r2.full_stream_text
    assert "你今天下午三点要开会。" in r2.full_stream_text

    logs = engine.logs_text()
    for tag in ("[BOOT]", "[INPUT]", "[RECALL]", "[PROMPT]", "[GENERATE]", "[PARSER]", "[MEMORY]"):
        assert tag in logs


def test_always_on_demo_engine_respond_stream_yields_incremental_chunks(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB)

    def _mock_stream(prompt_ids: list[int], max_new: int, temp: float, top_p: float):
        for tid in tok.encode("整理思路。</think><tool>流式回复完成。</tool>"):
            yield tid

    engine = AlwaysOnDemoEngine(tokenizer=tok, stream_generate_fn=_mock_stream, log_dir=tmp_path)
    chunks = list(engine.respond_stream("测试流式输出"))
    assert len(chunks) >= 3
    assert any(not c.is_final for c in chunks)
    assert chunks[-1].is_final is True
    assert chunks[-1].think_text == "整理思路。"
    assert chunks[-1].tool_reply == "流式回复完成。"
    assert chunks[-1].raw_decoded == "整理思路。</think><tool>流式回复完成。</tool>"
    assert "<input " in chunks[-1].full_stream_text
    assert "<think>整理思路。</think><tool>流式回复完成。</tool>" in chunks[-1].full_stream_text
    assert chunks[-1].episode_count == 1
    assert "[STREAM_START]" in engine.logs_text()


def test_serve_gradio_demo_cli_dry_run() -> None:
    rc = serve_gradio_demo.main(["--vocab-path", str(VOCAB), "--dry-run"])
    assert rc == 0
