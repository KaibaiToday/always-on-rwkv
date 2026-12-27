"""Full 5-layer E2E integration tests driven by real 65k-vocab RwkvWorldTokenizer."""

from __future__ import annotations

from pathlib import Path

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.memory import (
    Consolidator,
    EpisodicLog,
    MemoStore,
    RecallEngine,
    SleepReplayer,
    ValueGate,
)
from always_on.perception.adapters import EnvAggregator, TextAdapter
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.surprise import SurpriseGate
from always_on.runtime.worker import MockWorker
from always_on.train.dataset import load_samples_jsonl, pack_bfd
from always_on.train.sft_trainer import collate_packed_batches
from scripts.export_training_corpus import export_corpus

ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def test_real_65k_vocab_full_five_layer_e2e(tmp_path: Path) -> None:
    tok = RwkvWorldTokenizer(VOCAB_PATH)
    fact_text = "我的秘密代号是白鹭88"
    fact_ids = set(tok.encode(fact_text))
    nll_overrides = {tid: 9.0 for tid in fact_ids}

    script = (
        "思考用户刚才提到的代号</think>"
        "<tool>收到，已记住。</tool>"
        "整理记忆</think>"
        "<memo>\n目标: 自然对话\n进展: 已记录代号\n待办: 无\n用户: 代号白鹭88\n</memo>"
    )
    worker = MockWorker(
        scripted_tokens=tok.encode(script),
        default_nll=1.0,
        nll_overrides=nll_overrides,
        weight_sha="rwkv7-1.5b-sim",
    )
    asm = StreamAssembler(tokenizer=tok)
    state_mgr = StateManager(StateVersion("rwkv7-1.5b-sim", tokenizer_sha="mock-tok"), ring_size=8)
    ep_log = EpisodicLog(tmp_path / "ep.jsonl")
    sg = SurpriseGate(baseline_window=32, write_gate_z=1.5)
    for v in (1.0, 1.0, 1.0, 1.1):
        sg.observe(v)

    memo_store = MemoStore()
    delivered: list[str] = []
    ex = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=state_mgr,
        parser=StreamParser(tokenizer=tok),
        bus=InputBus(min_source_interval_ms=0, max_interrupts_per_200ms=10),
        env_agg=EnvAggregator(start_time=0.0),
        outbox=Outbox(min_interval_s=0.0, sink=delivered.append),
        monitor=ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99),
        ladder=ImmunityLadder(),
        env_period_s=50.0,
        surprise_gate=sg,
        memory_log=ep_log,
        recall_engine=RecallEngine(ep_log, k=3),
        value_gate=ValueGate(candidates_log_path=tmp_path / "cand.jsonl"),
        memo_store=memo_store,
        consolidator=Consolidator(),
    )
    ex.boot(goal="记住用户代号并自然对话", now=0.0)
    ad = TextAdapter(ex.bus)

    # 1. Inject high-surprise fact -> written to EpisodicLog
    ad.push_text(fact_text, now=0.1)
    ex.tick_once(0.15)
    assert len(ep_log.all_entries()) == 1

    # 2. Step through <tool> and <memo> using real 65k token IDs
    for i in range(1, 110):
        ex.tick_once(0.2 + i * 0.01)
    assert delivered == ["收到，已记住。"]
    assert memo_store.latest["用户"] == "代号白鹭88"

    # 3. Soft reset state and query -> <recall> retrieves verbatim fact
    ex._soft_or_hard_reset(now=2.0)
    ad.push_text("白鹭代号是什么", now=2.1)
    ex.tick_once(2.15)
    assert ex.recall_hits[-1] == 1
    assert fact_text in tok.decode(ex.state.history)

    # 4. Offline sleep replay updates memo without external output
    sleep_worker = MockWorker(
        scripted_tokens=tok.encode("<memo>\n目标: 自然对话\n进展: 睡眠整理完成\n</memo>")
    )
    rep = SleepReplayer().run_sleep_replay(
        worker=sleep_worker,
        assembler=asm,
        goal=ex.goal,
        memory_log=ep_log,
        memo_store=memo_store,
    )
    assert rep.memo_updated is True
    assert memo_store.latest["进展"] == "睡眠整理完成"


def test_real_65k_vocab_training_pipeline_e2e(tmp_path: Path) -> None:
    stats = export_corpus(
        output_dir=tmp_path / "corpus65k",
        samples_per_task=2,
        max_length=512,
        tokenizer_kind="rwkv",
        vocab_path=VOCAB_PATH,
    )
    assert stats["sample_count"] == 10
    samples = load_samples_jsonl(stats["corpus_path"])
    packed = pack_bfd(samples, max_length=512)
    batches = collate_packed_batches(packed, batch_size=2)
    assert len(batches) >= 1
    # Verify padding tokens have label=-100
    for b in batches:
        for lbl_row, mask_row in zip(b.labels, b.attention_mask):
            for lbl, att in zip(lbl_row, mask_row):
                if att == 0:
                    assert lbl == -100
