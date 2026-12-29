"""Config-driven runtime factory wiring all five Always-On RWKV layers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from always_on.config import load_config
from always_on.core.assembler import StreamAssembler, Tokenizer, Utf8ByteTokenizer
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.immunity.telemetry import TelemetryLogger
from always_on.memory.consolidate import Consolidator
from always_on.memory.gate import ValueGate
from always_on.memory.log import EpisodicLog
from always_on.memory.memo import MemoStore
from always_on.memory.recall import RecallEngine
from always_on.perception.adapters import EnvAggregator, TextAdapter
from always_on.runtime.ai00_worker import Ai00HttpWorker
from always_on.runtime.budget import BudgetController
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.surprise import SurpriseGate
from always_on.runtime.worker import MockWorker, ModelWorker, SamplingConfig


@dataclass
class RuntimeBundle:
    """Wired runtime components ready for interactive or scripted execution."""

    executive: Executive
    text_adapter: TextAdapter
    memory_log: EpisodicLog
    memo_store: MemoStore
    value_gate: ValueGate
    outbox: Outbox
    config: dict[str, Any]


def _resolve_tokenizer(vocab_path: str | Path | None) -> Tokenizer:
    if vocab_path is not None and Path(vocab_path).exists():
        return RwkvWorldTokenizer(vocab_path)
    return Utf8ByteTokenizer()


def build_runtime(
    config_path: str | Path,
    *,
    backend_override: str | None = None,
    scripted_text: str = "",
    log_dir: str | Path | None = None,
    vocab_path: str | Path | None = None,
) -> RuntimeBundle:
    """Build a complete Always-On runtime from a YAML config file."""
    cfg = load_config(config_path)
    w_cfg = cfg["worker"]
    s_cfg = cfg["sampling"]
    r_cfg = cfg["rhythm"]
    i_cfg = cfg.get("interrupt", {})
    o_cfg = cfg["output"]
    sup_cfg = cfg["surprise"]
    rec_cfg = cfg["recall"]
    g_cfg = cfg.get("gate", {})
    st_cfg = cfg["state"]
    imm_cfg = cfg.get("immunity", {})

    backend = backend_override or str(w_cfg["backend"])
    default_vocab = Path(__file__).resolve().parents[1] / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"
    tok = _resolve_tokenizer(vocab_path if vocab_path is not None else (default_vocab if default_vocab.exists() else None))

    worker: ModelWorker
    weight_sha = f"{backend}-rwkv7-1.5b"
    if backend == "mock":
        worker = MockWorker(scripted_tokens=tok.encode(scripted_text), weight_sha=weight_sha)
        tok_sha = "mock-tok"
    elif backend == "ai00_http":
        worker = Ai00HttpWorker(
            base_url=str(w_cfg.get("ai00_base_url", "http://127.0.0.1:65530/api/oai")),
            api_key=str(w_cfg.get("ai00_api_key", "ai00_is_good")),
            tokenizer=tok,
        )
        tok_sha = "rwkv-world"
    elif backend in ("cuda_torch", "cpu_torch"):
        from always_on.runtime.hf_loader import check_hf_repo, load_hf_hub_worker, load_hf_worker

        target_device = "cuda" if backend == "cuda_torch" else "cpu"
        dtype = str(w_cfg.get("dtype", "bf16"))
        repo_files = w_cfg.get("repo_files")
        model_path = w_cfg.get("model_path")
        if (
            repo_files is not None
            and model_path is not None
            and check_hf_repo(repo_files).ready
            and Path(model_path).exists()
        ):
            worker = load_hf_worker(
                hf_dir=repo_files,
                weights_path=model_path,
                device=target_device,
                dtype=dtype,
            )
            weight_sha = worker.weight_sha
            tok_sha = worker.tokenizer_sha
        elif w_cfg.get("base_id"):
            worker = load_hf_hub_worker(
                model_id=str(w_cfg["base_id"]),
                tokenizer=tok,
                device=target_device,
                dtype=dtype,
                adapter_dir=w_cfg.get("adapter_dir"),
            )
            weight_sha = worker.weight_sha
            tok_sha = worker.tokenizer_sha
        else:
            raise FileNotFoundError(
                f"Backend {backend!r} requires either valid local repo_files+model_path or worker.base_id"
            )
    else:
        raise ValueError(
            f"Unsupported backend {backend!r} in build_runtime(); use 'mock', 'ai00_http', 'cuda_torch', or 'cpu_torch'"
        )

    asm = StreamAssembler(
        tokenizer=tok,
        max_recall_tokens=int(rec_cfg.get("budget_tokens", 256)),
        max_recall_item_tokens=int(rec_cfg.get("max_item_tokens", 128)),
        max_tool_chars=int(o_cfg.get("max_chars", 800)),
    )

    log_root = Path(log_dir) if log_dir is not None else None
    state_mgr = StateManager(
        version=StateVersion(weight_sha=weight_sha, tokenizer_sha=tok_sha),
        ring_size=int(st_cfg.get("ring_size", 8)),
        max_named=int(st_cfg.get("disk_checkpoints", 100)),
        disk_dir=(log_root / "states") if log_root is not None else None,
    )
    parser = StreamParser(tokenizer=tok)
    bus = InputBus(
        min_source_interval_ms=int(i_cfg.get("min_source_interval_ms", 300)),
        max_interrupts_per_200ms=int(i_cfg.get("max_interrupts_per_200ms", 1)),
    )
    env_agg = EnvAggregator(start_time=0.0)
    outbox = Outbox(
        min_interval_s=float(o_cfg.get("min_interval_s", 2.0)),
        max_per_minute=int(o_cfg.get("max_per_minute", 12)),
        max_chars=int(o_cfg.get("max_chars", 800)),
        dedup_similarity=float(o_cfg.get("dedup_similarity", 0.9)),
        dedup_window=int(o_cfg.get("dedup_window", 5)),
        audit_log_path=(log_root / "outbox_audit.jsonl") if log_root is not None else None,
    )
    monitor = ImmunityMonitor(
        rep4_warn=float(imm_cfg.get("rep4_warn", 0.15)),
        rep4_danger=float(imm_cfg.get("rep4_danger", 0.30)),
        think_leak_warn=float(imm_cfg.get("think_leak_warn", 0.05)),
        state_norm_drift_warn=float(imm_cfg.get("state_norm_drift_warn", 0.30)),
    )
    ladder = ImmunityLadder()
    sampling = SamplingConfig(
        temperature=float(s_cfg.get("temperature", 0.9)),
        top_p=float(s_cfg.get("top_p", 0.6)),
        repetition_penalty=float(s_cfg.get("repetition_penalty", 1.08)),
        forbidden=tuple(s_cfg.get("forbidden", ())),
        forbidden_in_tool=tuple(s_cfg.get("forbidden_in_tool", ())),
    )

    surprise_gate = SurpriseGate(
        baseline_window=int(sup_cfg.get("baseline_window", 512)),
        write_gate_z=float(sup_cfg.get("write_gate_z", 2.0)),
        danger_z=float(sup_cfg.get("danger_z", 4.0)),
        correction_bonus=float(sup_cfg.get("correction_bonus", 3.0)),
    )
    memory_log = EpisodicLog((log_root / "episodes.jsonl") if log_root is not None else None)
    recall_engine = RecallEngine(
        memory_log,
        k=int(rec_cfg.get("k", 3)),
        max_per_hour=int(rec_cfg.get("max_per_hour", 120)),
    )
    value_gate = ValueGate(
        correction_keywords=tuple(g_cfg.get("correction_keywords", ())),
        preference_keywords=tuple(g_cfg.get("preference_keywords", ())),
        repeat_similarity=float(g_cfg.get("repeat_similarity", 0.8)),
        candidates_log_path=(log_root / "candidates.jsonl") if log_root is not None else None,
    )
    memo_store = MemoStore()
    consolidator = Consolidator(
        consolidate_tokens=int(r_cfg.get("consolidate_tokens", 16000)),
        consolidate_minutes=float(r_cfg.get("consolidate_minutes", 15)),
    )

    executive = Executive(
        worker=worker,
        assembler=asm,
        state_mgr=state_mgr,
        parser=parser,
        bus=bus,
        env_agg=env_agg,
        outbox=outbox,
        monitor=monitor,
        ladder=ladder,
        sampling=sampling,
        env_period_s=float(r_cfg.get("env_period_s", 1.0)),
        snapshot_period_s=1.0 / max(1.0, float(st_cfg.get("snapshot_hz", 1.0))),
        max_tool_tokens=int(i_cfg.get("max_tool_tokens", 512)),
        think_hz=float(r_cfg.get("think_hz", 4.0)),
        think_hz_idle=float(r_cfg.get("think_hz_idle", 2.0)),
        surprise_gate=surprise_gate,
        memory_log=memory_log,
        recall_engine=recall_engine,
        value_gate=value_gate,
        memo_store=memo_store,
        consolidator=consolidator,
        stream_log_path=(log_root / "stream.jsonl") if log_root is not None else None,
        telemetry_logger=TelemetryLogger(log_root / "telemetry.jsonl") if log_root is not None else None,
        budget_controller=BudgetController(),
    )
    return RuntimeBundle(
        executive=executive,
        text_adapter=TextAdapter(bus),
        memory_log=memory_log,
        memo_store=memo_store,
        value_gate=value_gate,
        outbox=outbox,
        config=cfg,
    )
