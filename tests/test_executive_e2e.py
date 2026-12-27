"""Phase 1 end-to-end tests for ForbiddenPhraseMask and Executive loop."""

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.perception.adapters import EnvAggregator, TextAdapter
from always_on.runtime.bus import InputBus, ObsPriority
from always_on.runtime.executive import Executive
from always_on.runtime.parser import ParserState, StreamParser
from always_on.runtime.sampling import ForbiddenPhraseMask
from always_on.runtime.worker import MockWorker


def _build_executive(scripted_text: str, *, max_tool_tokens: int = 512):
    tok = Utf8ByteTokenizer()
    worker = MockWorker(scripted_tokens=tok.encode(scripted_text), weight_sha="mock-rwkv7-1.5b")
    asm = StreamAssembler(tokenizer=tok)
    state_mgr = StateManager(StateVersion(weight_sha="mock-rwkv7-1.5b", tokenizer_sha="mock-tok"), ring_size=8)
    parser = StreamParser(tokenizer=tok)
    bus = InputBus(min_source_interval_ms=300, max_interrupts_per_200ms=5)
    env_agg = EnvAggregator(start_time=0.0)
    delivered: list[str] = []
    outbox = Outbox(min_interval_s=0.0, sink=delivered.append)
    monitor = ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99)
    ladder = ImmunityLadder()
    exec_loop = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=state_mgr,
        parser=parser,
        bus=bus,
        env_agg=env_agg,
        outbox=outbox,
        monitor=monitor,
        ladder=ladder,
        env_period_s=5.0,
        snapshot_period_s=1.0,
        max_tool_tokens=max_tool_tokens,
    )
    return exec_loop, tok, bus, delivered


def test_forbidden_phrase_mask_rules() -> None:
    mask = ForbiddenPhraseMask()
    # Standalone '<' is allowed (e.g. a < b)
    assert mask.is_token_allowed("a ", "<", in_tool=False) is True
    assert mask.is_token_allowed("a <", " b", in_tool=False) is True

    # Completing orchestrator tags is blocked
    assert mask.is_token_allowed("<en", "v", in_tool=False) is False
    assert mask.is_token_allowed("<inpu", "t", in_tool=False) is False
    assert mask.is_token_allowed("<recal", "l", in_tool=False) is False
    assert mask.is_token_allowed("<tool_resul", "t", in_tool=False) is False
    assert mask.is_token_allowed("<abor", "t", in_tool=False) is False

    # Nested <tool is allowed outside tool, blocked inside tool
    assert mask.is_token_allowed("<too", "l", in_tool=False) is True
    assert mask.is_token_allowed("<too", "l", in_tool=True) is False


def test_executive_boot_preemption_and_outbox_delivery() -> None:
    # Model thinks, then closes think, then outputs <tool>在的。</tool>
    script = "先想想</think><tool>在的。</tool>继续想"
    ex, tok, bus, delivered = _build_executive(script)
    ex.boot(goal="自然对话", now=0.0)
    text_ad = TextAdapter(bus)

    # Step 2 tokens inside <think>
    ex.tick_once(0.1)
    ex.tick_once(0.2)
    assert ex.parser.in_think() is True

    # User message arrives -> preempts at next tick_once
    text_ad.push_text("在吗", now=0.25)
    step_info = ex.tick_once(0.3)
    assert step_info["preempted"] is True

    # Run remaining scripted tokens
    for i in range(4, len(tok.encode(script)) + 2):
        ex.tick_once(0.3 + i * 0.05)

    assert delivered == ["在的。"]
    # ToolResultEvent should have been queued & injected back into stream
    assert ex.injected_obs_count >= 2


def test_executive_atomic_tool_segment_not_preempted_until_close() -> None:
    # Model opens <tool> immediately
    script = "<tool>正在输出中</tool>后续"
    ex, tok, bus, delivered = _build_executive(script)
    ex.boot(goal="测试原子段", now=0.0)
    text_ad = TextAdapter(bus)

    # Advance until inside <tool>
    open_len = len(tok.encode("<tool>正在"))
    for i in range(open_len):
        ex.tick_once(0.1 + i * 0.05)
    assert ex.parser.state == ParserState.TOOL

    # User message arrives while inside <tool> -> must wait (Invariant I2)
    text_ad.push_text("打断一下", now=1.0)
    info_during = ex.tick_once(1.1)
    assert info_during["preempted"] is False
    assert bus.size == 1

    # Advance until </tool> closes; then next tick preempts
    while ex.parser.state == ParserState.TOOL:
        ex.tick_once(1.2)
    info_after = ex.tick_once(1.3)
    assert info_after["preempted"] is True
    assert delivered == ["正在输出中"]


def test_executive_aborts_overlong_tool_and_handles_empty_tool() -> None:
    # Overlong tool (> max_tool_tokens=10)
    ex, tok, bus, delivered = _build_executive("<tool>123456789012345</tool>", max_tool_tokens=10)
    ex.boot(goal="测试超长", now=0.0)

    aborted_seen = False
    for i in range(25):
        info = ex.tick_once(0.1 * (i + 1))
        if info["aborted"]:
            aborted_seen = True
            break
    assert aborted_seen is True
    assert delivered == []
    # Next queued observation should be ToolResultEvent(status="aborted")
    obs = bus.pop_ready(10.0)
    assert obs is not None
    assert obs.priority == ObsPriority.TOOL_RESULT
    assert obs.event.status == "aborted"

    # Empty <tool></tool>
    ex2, _, bus2, delivered2 = _build_executive("</think><tool></tool>")
    ex2.boot(goal="测试空段", now=0.0)
    for i in range(25):
        ex2.tick_once(0.1 * (i + 1))
    assert delivered2 == []
    assert ex2.injected_obs_count >= 1
