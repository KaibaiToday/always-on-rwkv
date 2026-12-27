"""Unit tests for always_on.runtime.parser (StreamParser)."""

from always_on.core.assembler import Utf8ByteTokenizer
from always_on.runtime.parser import ParsedToolEvent, ParserState, StreamParser


def test_normal_streaming_chinese_utf8_and_tool_extraction() -> None:
    tok = Utf8ByteTokenizer()
    parser = StreamParser(tokenizer=tok)

    parser.on_orchestrator_open_think()
    assert parser.in_think() is True
    assert parser.in_atomic_segment() is False

    parser.push_tokens(tok.encode("用户在打招呼。"))
    assert parser.segment_token_count() > 0
    assert parser.in_think() is True

    parser.push_tokens(tok.encode("</think>"))
    assert parser.state == ParserState.OUTSIDE

    parser.push_tokens(tok.encode("<tool>在的。\n怎么了？</tool>"))
    assert parser.state == ParserState.OUTSIDE
    assert parser.in_atomic_segment() is False
    assert parser.tool_closed() is True
    assert parser.take_tool_text() == "在的。\n怎么了？"
    assert parser.tool_closed() is False


def test_atomic_segment_invariant_inside_tool_and_memo() -> None:
    tok = Utf8ByteTokenizer()
    parser = StreamParser(tokenizer=tok)

    parser.push_tokens(tok.encode("<tool>正在说话"))
    assert parser.state == ParserState.TOOL
    assert parser.in_atomic_segment() is True
    assert parser.segment_token_count() == len(tok.encode("正在说话"))

    parser.push_tokens(tok.encode("</tool>"))
    assert parser.in_atomic_segment() is False

    parser.push_tokens(tok.encode("<memo>目标: 测试"))
    assert parser.state == ParserState.MEMO
    assert parser.in_atomic_segment() is True

    parser.push_tokens(tok.encode("</memo>"))
    assert parser.in_atomic_segment() is False
    assert parser.memo_closed() is True


def test_empty_and_whitespace_tool_segments_emit_empty_status() -> None:
    tok = Utf8ByteTokenizer()
    parser = StreamParser(tokenizer=tok)

    parser.push_tokens(tok.encode("<tool></tool><tool>  \n\t </tool>"))
    assert parser.tool_closed() is False
    assert parser.take_tool_text() is None
    events = parser.take_tool_events()
    assert events == [
        ParsedToolEvent(status="empty", text=""),
        ParsedToolEvent(status="empty", text=""),
    ]


def test_unclosed_tool_on_abort_emits_aborted_and_discards_text() -> None:
    tok = Utf8ByteTokenizer()
    parser = StreamParser(tokenizer=tok)

    parser.push_tokens(tok.encode("<tool>说到一半被强行中止"))
    assert parser.in_atomic_segment() is True

    parser.on_abort()
    assert parser.state == ParserState.OUTSIDE
    assert parser.in_atomic_segment() is False
    assert parser.tool_closed() is False
    assert parser.take_tool_events() == [ParsedToolEvent(status="aborted", text="")]


def test_nested_tool_fault_tolerance_outermost_pairing() -> None:
    tok = Utf8ByteTokenizer()
    parser = StreamParser(tokenizer=tok)

    parser.push_tokens(tok.encode("<tool>外层<tool>内层</tool>尾部</tool>"))
    assert parser.state == ParserState.OUTSIDE
    assert parser.take_tool_text() == "外层内层尾部"


def test_implicit_think_close_when_tool_or_memo_opens() -> None:
    tok = Utf8ByteTokenizer()
    parser = StreamParser(tokenizer=tok)

    parser.on_orchestrator_open_think()
    parser.push_tokens(tok.encode("直接开口<tool>你好</tool>"))
    assert parser.take_tool_text() == "你好"
    assert parser.state == ParserState.OUTSIDE

    parser.on_orchestrator_open_think()
    parser.push_tokens(tok.encode("直接固化<memo>\n目标: A\n</memo>"))
    assert parser.memo_closed() is True
    assert parser.take_memo() == "\n目标: A\n"
    assert parser.state == ParserState.OUTSIDE


def test_multiple_consecutive_tool_segments_in_one_stream() -> None:
    tok = Utf8ByteTokenizer()
    parser = StreamParser(tokenizer=tok)

    parser.push_tokens(tok.encode("<tool>第一句</tool><tool>第二句</tool>"))
    assert parser.take_tool_text() == "第一句"
    assert parser.take_tool_text() == "第二句"
    assert parser.take_tool_text() is None
