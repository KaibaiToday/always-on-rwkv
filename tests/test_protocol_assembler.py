"""Unit tests for always_on.core.protocol and always_on.core.assembler."""

import pytest

from always_on.core import (
    ALL_TAGS,
    FORBIDDEN_IN_TOOL,
    FORBIDDEN_PHRASES,
    MODEL_TAGS,
    ORCHESTRATOR_TAGS,
    EnvEvent,
    InputEvent,
    RecallItem,
    SegmentKind,
    StreamAssembler,
    ToolResultEvent,
    sanitize_text,
)


def test_protocol_tag_inventory_and_forbidden_invariants() -> None:
    # v1 spec: 10 tags = 2 preamble + 3 model + 5 orchestrator
    assert len(ALL_TAGS) == 10
    assert set(MODEL_TAGS) == {"think", "tool", "memo"}
    assert set(ORCHESTRATOR_TAGS) == {"env", "input", "recall", "tool_result", "abort"}
    # Invariant I3: all orchestrator tags are blocked in FORBIDDEN_PHRASES
    for tag in ORCHESTRATOR_TAGS:
        assert f"<{tag}" in FORBIDDEN_PHRASES
    assert "<tool" in FORBIDDEN_IN_TOOL


def test_env_render_fixed_key_order_precision_and_optional_omission() -> None:
    asm = StreamAssembler()
    ev = EnvEvent(
        t="14:03:21",
        dt=1.04,
        idle=12.44,
        tok=37,
        since_memo=4120,
        ch='noise:"42dB"\n',
        budget="memo_due",
        note="stale",
    )
    seg = asm.render_env(ev)
    assert seg.kind == SegmentKind.ENV
    assert seg.text == (
        '<env t="14:03:21" dt="1.0s" idle="12.4s" tok="37" since_memo="4120" '
        "ch=\"noise:'42dB' \" budget=\"memo_due\" note=\"stale\"/>\n"
    )
    assert seg.content_span is None
    assert not any(seg.loss_mask)

    # Partial fields allowed (training field-drop randomization, §3.3)
    sparse = EnvEvent(t="09:00:00", dt=0.5)
    assert sparse.render() == '<env t="09:00:00" dt="0.5s"/>'


def test_input_content_span_truncation_and_loss_mask() -> None:
    asm = StreamAssembler(max_input_tokens=6)
    ev = InputEvent(src="user", event_id=7, pri=0, text="abcdefXYZ", final=True)
    seg = asm.render_input(ev)

    assert seg.kind == SegmentKind.INPUT
    assert seg.truncated is True
    assert 'src="user" id="7" pri="0" final="1" truncated="1"' in seg.text
    assert not any(seg.loss_mask)

    # content_span must decode to the exact truncated content (no XML tags)
    assert seg.content_span is not None
    start, end = seg.content_span
    assert asm.tokenizer.decode(seg.token_ids[start:end]) == "abcdef"


def test_recall_verbatim_ids_and_budget_enforcement() -> None:
    asm = StreamAssembler(max_recall_tokens=60, max_recall_item_tokens=30)
    items = [
        RecallItem(entry_id=41, timestamp="09:00:20", speaker="user", text="hello world"),
        RecallItem(entry_id=57, timestamp="09:00:35", speaker="out", text="second entry"),
        RecallItem(entry_id=88, timestamp="09:02:10", speaker="user", text="third entry overflows"),
    ]
    seg = asm.render_recall("hello", items)
    assert seg is not None
    assert seg.kind == SegmentKind.RECALL
    assert not any(seg.loss_mask)
    # First item is ~30 bytes, second item ~30 bytes, third should be dropped by budget
    assert 'ids="41"' in seg.text or 'ids="41,57"' in seg.text
    assert "#88" not in seg.text
    assert seg.truncated is True
    assert seg.content_span is not None
    s, e = seg.content_span
    body = asm.tokenizer.decode(seg.token_ids[s:e])
    assert body.startswith("[#41 09:00:20] user: hello")

    # Empty recall returns None
    assert asm.render_recall("q", []) is None
    # Budget too small for even 1 item returns None
    assert asm.render_recall("q", items, budget_tokens=5) is None


def test_tool_result_validation_and_rendering() -> None:
    asm = StreamAssembler()
    seg = asm.render_tool_result(
        ToolResultEvent(status="rejected", event_id=7, reason="rate_limit")
    )
    assert seg.text == '<tool_result id="7" status="rejected" reason="rate_limit"/>\n'
    assert not any(seg.loss_mask)

    with pytest.raises(ValueError, match="Invalid tool_result status"):
        ToolResultEvent(status="unknown")  # type: ignore[arg-type]


def test_think_loss_mask_forced_vs_natural_close() -> None:
    asm = StreamAssembler()

    forced = asm.render_think_body("abc", forced_close=True)
    open_len = len(asm.tokenizer.encode("<think>"))
    body_len = len(asm.tokenizer.encode("abc"))
    close_len = len(asm.tokenizer.encode("</think>"))
    assert forced.loss_mask[:open_len] == (False,) * open_len
    assert forced.loss_mask[open_len : open_len + body_len] == (True,) * body_len
    assert forced.loss_mask[open_len + body_len :] == (False,) * close_len

    natural = asm.render_think_body("abc", forced_close=False)
    assert natural.loss_mask[open_len + body_len :] == (True,) * close_len


def test_tool_plain_text_and_memo_canonical_format() -> None:
    asm = StreamAssembler(max_tool_chars=10)
    tool_seg = asm.render_tool("在的。\n怎么了？1234567890")
    assert tool_seg.truncated is True
    assert all(tool_seg.loss_mask)
    assert tool_seg.text == "<tool>在的。\n怎么了？12</tool>"

    memo_seg = asm.render_memo({"用户": "偏好简洁", "目标": "保持自然对话"})
    assert all(memo_seg.loss_mask)
    expected_lines = [
        "<memo>",
        "目标: 保持自然对话",
        "进展: ",
        "待办: ",
        "用户: 偏好简洁",
        "</memo>",
    ]
    assert memo_seg.text == "\n".join(expected_lines)


def test_sanitize_text_strips_control_chars_keeps_newline_and_tab() -> None:
    raw = "hi\x00\x07\tthere\nline2\x1f"
    assert sanitize_text(raw) == "hi\tthere\nline2"
