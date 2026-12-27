"""Unit and integration tests for L1/L2 online learning memory stack."""

import json
from pathlib import Path
import pytest

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.memory import (
    Consolidator,
    EpisodicLog,
    MemoStore,
    RecallEngine,
    ValueGate,
    parse_memo,
)
from always_on.perception.adapters import EnvAggregator, TextAdapter
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.surprise import SurpriseGate
from always_on.runtime.worker import MockWorker


def test_surprise_gate_z_score_and_importance() -> None:
    gate = SurpriseGate(baseline_window=10, write_gate_z=2.0, danger_z=4.0, correction_bonus=3.0)
    # Seed baseline with slight variance around 1.0
    for val in (0.9, 1.1, 1.0, 0.95, 1.05):
        r = gate.observe(val)
        assert r.should_write is False

    # High surprise injection (> 2 sigma)
    high = gate.observe(2.5, is_correction=True)
    assert high.z_score > 2.0
    assert high.should_write is True
    assert high.is_danger is True
    assert high.importance == pytest.approx(8.0)  # clipped 5.0 + bonus 3.0


def test_episodic_log_jsonl_roundtrip_and_bm25_recall(tmp_path: Path) -> None:
    log_path = tmp_path / "episodes.jsonl"
    log = EpisodicLog(log_path)
    log.append(timestamp="09:00:20", kind="input", speaker="user", text="今天要交项目报告", surprise=3.2, z_score=2.5, importance=2.5)
    log.append(timestamp="09:01:00", kind="input", speaker="user", text="中午吃牛肉面", surprise=2.8, z_score=2.1, importance=2.1)
    log.append(timestamp="09:02:10", kind="input", speaker="user", text="Report deadline is Friday", surprise=3.5, z_score=2.7, importance=2.7)

    # Reload from disk
    reloaded = EpisodicLog(log_path)
    assert len(reloaded.all_entries()) == 3
    assert reloaded.recent(1)[0].entry_id == 3

    recall = RecallEngine(reloaded, k=2, max_per_hour=2)
    zh_hits = recall.retrieve("报告还顺利吗", now=10.0)
    assert len(zh_hits) >= 1
    assert zh_hits[0].entry_id == 1
    assert zh_hits[0].text == "今天要交项目报告"  # Verbatim I8

    en_hits = recall.retrieve("Friday deadline", now=20.0)
    assert len(en_hits) >= 1
    assert en_hits[0].entry_id == 3

    # Hourly budget exhausted on 3rd call
    assert recall.retrieve("报告", now=30.0) == []


def test_value_gate_routes_preferences_to_memo_and_corrections_to_candidates(tmp_path: Path) -> None:
    cand_path = tmp_path / "candidates.jsonl"
    gate = ValueGate(candidates_log_path=cand_path)

    d_pref = gate.evaluate("记住我喜欢简短的回答", now=1.0)
    assert d_pref.event == "preference"
    assert d_pref.route_to_memo is True
    assert d_pref.should_log_candidate is False

    d_corr = gate.evaluate("不对，应该是北京", now=2.0)
    assert d_corr.event == "correction"
    assert d_corr.should_log_candidate is True
    assert d_corr.route_to_memo is False

    d_rep1 = gate.evaluate("明天几点开会？", now=3.0)
    d_rep2 = gate.evaluate("明天几点开会？", now=4.0)
    assert d_rep1.event == "none"
    assert d_rep2.event == "repeat"

    lines = [json.loads(line) for line in cand_path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in lines] == ["correction", "repeat"]


def test_memo_store_fault_tolerant_parse_and_consolidator_soft_reset() -> None:
    raw = "目标: 保持自然对话\n进展：已问候: 第一轮\n无效行没有冒号\n用户: 偏好简洁"
    parsed = parse_memo(raw)
    assert parsed["目标"] == "保持自然对话"
    assert parsed["进展"] == "已问候: 第一轮"
    assert parsed["待办"] == ""
    assert parsed["用户"] == "偏好简洁"

    store = MemoStore()
    store.store_raw(raw)
    assert store.latest_raw is not None
    assert "<memo>" in store.latest_raw

    tok = Utf8ByteTokenizer()
    worker = MockWorker()
    asm = StreamAssembler(tokenizer=tok)
    cons = Consolidator(consolidate_tokens=100, consolidate_minutes=1.0, recent_obs_k=2)
    assert cons.is_due(tokens_since_memo=100, elapsed_s=10.0) is True

    new_state = cons.soft_reset(
        worker=worker,
        assembler=asm,
        goal="保持自然对话",
        latest_memo_text=store.latest_raw,
        recent_obs_texts=["obs1", "obs2", "obs3"],
    )
    decoded = tok.decode(new_state.history)
    assert "保持自然对话" in decoded
    assert "obs1" not in decoded  # only recent_obs_k=2 kept
    assert "obs2" in decoded and "obs3" in decoded


def test_executive_l1_l2_integration_teach_soft_reset_and_recall(tmp_path: Path) -> None:
    tok = Utf8ByteTokenizer()
    # Map token bytes of the key fact to high NLL so SurpriseGate triggers write
    fact_text = "我的暗号是蓝鲸42"
    fact_bytes = set(tok.encode(fact_text))
    nll_overrides = {b: 8.0 for b in fact_bytes}
    worker = MockWorker(
        scripted_tokens=tok.encode("思考中<memo>\n目标: 对话\n用户: 暗号蓝鲸42\n</memo>继续"),
        default_nll=1.0,
        nll_overrides=nll_overrides,
        weight_sha="mock-rwkv7-1.5b",
    )
    asm = StreamAssembler(tokenizer=tok)
    state_mgr = StateManager(StateVersion("mock-rwkv7-1.5b", tokenizer_sha="mock-tok"), ring_size=8)
    parser = StreamParser(tokenizer=tok)
    bus = InputBus(min_source_interval_ms=0, max_interrupts_per_200ms=10)
    env_agg = EnvAggregator(start_time=0.0)
    outbox = Outbox(min_interval_s=0.0)
    monitor = ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99)
    ladder = ImmunityLadder()

    surprise_gate = SurpriseGate(baseline_window=32, write_gate_z=1.5)
    # Seed baseline with low NLL observations so fact_text stands out
    for _ in range(5):
        surprise_gate.observe(1.0)
    surprise_gate.observe(1.1)

    ep_log = EpisodicLog(tmp_path / "ep.jsonl")
    recall_eng = RecallEngine(ep_log, k=3)
    val_gate = ValueGate(candidates_log_path=tmp_path / "cand.jsonl")
    memo_store = MemoStore()
    cons = Consolidator()

    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=state_mgr,
        parser=parser,
        bus=bus,
        env_agg=env_agg,
        outbox=outbox,
        monitor=monitor,
        ladder=ladder,
        surprise_gate=surprise_gate,
        memory_log=ep_log,
        recall_engine=recall_eng,
        value_gate=val_gate,
        memo_store=memo_store,
        consolidator=cons,
    )
    ex.boot(goal="记住用户事实", now=0.0)
    text_ad = TextAdapter(bus)

    # 1. Teach high-surprise fact -> written to EpisodicLog
    text_ad.push_text(fact_text, now=0.1)
    ex.tick_once(0.15)
    assert len(ep_log.all_entries()) == 1

    # 2. Let model emit <memo>...</memo>, then soft reset state
    for i in range(60):
        ex.tick_once(0.2 + i * 0.01)
    assert memo_store.latest["用户"] == "暗号蓝鲸42"

    ex._soft_or_hard_reset(now=2.0)

    # 3. Ask query after state reset -> <recall> must retrieve verbatim fact
    text_ad.push_text("暗号是什么", now=2.1)
    ex.tick_once(2.15)
    assert ex.recall_hits[-1] == 1
    assert fact_text in tok.decode(ex.state.history)
