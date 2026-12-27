"""Unit tests for RwkvWorldTokenizer against the real RWKV vocab JSON."""

from pathlib import Path

from always_on.core.assembler import StreamAssembler
from always_on.core.protocol import InputEvent
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.runtime.parser import StreamParser

VOCAB_PATH = Path(__file__).resolve().parents[1] / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_rwkv_world_tokenizer_roundtrip_chinese_english_and_tags() -> None:
    tok = RwkvWorldTokenizer(VOCAB_PATH)
    assert tok.vocab_size > 65000

    samples = [
        "你好，世界！",
        "Always-On RWKV-7 1.5B agent test 12345.",
        '<env t="14:03:21" dt="1.0s" idle="12.4s" tok="37"/>',
        '<input src="user" id="7" pri="0">今天要交报告</input>',
        '<recall q="报告" k="1" ids="41">[#41 09:00:20] user: 今天要交报告</recall>',
        "<think>用户在打招呼。</think><tool>在的。\n怎么了？</tool>",
    ]
    for s in samples:
        ids = tok.encode(s)
        assert len(ids) > 0
        assert len(ids) <= len(s.encode("utf-8"))
        assert tok.decode(ids) == s


def test_rwkv_world_tokenizer_with_assembler_and_parser() -> None:
    tok = RwkvWorldTokenizer(VOCAB_PATH)
    asm = StreamAssembler(tokenizer=tok)
    parser = StreamParser(tokenizer=tok)

    ev = InputEvent(src="user", event_id=1, pri=0, text="在吗？帮我记一下")
    seg = asm.render_input(ev)
    assert seg.content_span is not None
    s, e = seg.content_span
    assert tok.decode(seg.token_ids[s:e]) == "在吗？帮我记一下"

    parser.on_orchestrator_open_think()
    parser.push_tokens(tok.encode("收到，先想想</think><tool>在的，请说。</tool>"))
    assert parser.take_tool_text() == "在的，请说。"
