"""Local CPU performance & memory footprint profiler for Always-On RWKV."""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import random
import tempfile
import time
import tracemalloc
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.memory import EpisodicLog, RecallEngine
from always_on.perception.adapters import EnvAggregator
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.worker import MockWorker

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOCAB = ROOT / "assets" / "tokenizer" / "rwkv_vocab_v20230424.json"


def _get_rss_mb() -> float | None:
    try:
        import ctypes.wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        return None
    return None


def run_profile(
    *,
    vocab_path: str | Path = DEFAULT_VOCAB,
    episodes_count: int = 1000,
    bm25_queries: int = 50,
    exec_steps: int = 5000,
) -> dict[str, Any]:
    """Profile tokenizer, BM25 recall, and Executive runtime throughput & memory."""
    tracemalloc.start()

    t0 = time.perf_counter()
    tok = RwkvWorldTokenizer(vocab_path)
    tok_load_ms = (time.perf_counter() - t0) * 1000.0

    sample_text = "今天下午三点前必须完成项目报告并且发给团队成员确认。" * 20
    t1 = time.perf_counter()
    encoded_count = 0
    for _ in range(50):
        ids = tok.encode(sample_text)
        _ = tok.decode(ids)
        encoded_count += len(ids)
    tok_elapsed = max(1e-6, time.perf_counter() - t1)
    tok_throughput = encoded_count / tok_elapsed

    with tempfile.TemporaryDirectory() as tmp:
        ep_log = EpisodicLog(Path(tmp) / "ep.jsonl")
        for i in range(episodes_count):
            ep_log.append(
                timestamp=f"09:{i // 60:02d}:{i % 60:02d}",
                kind="input",
                speaker="user",
                text=f"第{i}条记录：关于项目{i % 20}的报告进度与会议安排",
                surprise=3.0,
                z_score=2.5,
            )
        recall = RecallEngine(ep_log, k=3, max_per_hour=max(1000, bm25_queries + 10))
        t2 = time.perf_counter()
        for q_i in range(bm25_queries):
            recall.retrieve(f"项目{q_i % 20} 报告进度", now=100.0 + q_i)
        bm25_ms_per_query = ((time.perf_counter() - t2) * 1000.0) / max(1, bm25_queries)

    rng = random.Random(42)
    byte_tok = Utf8ByteTokenizer()
    script_toks = rng.choices(range(ord("a"), ord("z") + 1), k=exec_steps + 64)
    ex = Executive(
        worker=MockWorker(scripted_tokens=script_toks, weight_sha="prof"),
        assembler=StreamAssembler(tokenizer=byte_tok),
        state_mgr=StateManager(StateVersion("prof", tokenizer_sha="mock-tok"), ring_size=8),
        parser=StreamParser(tokenizer=byte_tok),
        bus=InputBus(),
        env_agg=EnvAggregator(start_time=0.0),
        outbox=Outbox(),
        monitor=ImmunityMonitor(rep4_warn=0.99, rep4_danger=0.99),
        ladder=ImmunityLadder(),
        env_period_s=2.0,
        snapshot_period_s=1.0,
    )
    ex.boot(goal="性能压测", now=0.0)
    t3 = time.perf_counter()
    for i in range(1, exec_steps + 1):
        ex.tick_once(now=i * 0.05)
    exec_elapsed = max(1e-6, time.perf_counter() - t3)
    exec_steps_per_sec = exec_steps / exec_elapsed

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_mb = _get_rss_mb()

    return {
        "tokenizer_load_ms": round(tok_load_ms, 2),
        "tokenizer_tok_per_sec": round(tok_throughput, 1),
        "bm25_episodes": episodes_count,
        "bm25_ms_per_query": round(bm25_ms_per_query, 3),
        "executive_steps": exec_steps,
        "executive_steps_per_sec": round(exec_steps_per_sec, 1),
        "tracemalloc_peak_mb": round(peak_bytes / (1024 * 1024), 2),
        "process_rss_mb": rss_mb,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Profile local Always-On RWKV CPU/RAM baseline")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    metrics = run_profile(
        episodes_count=args.episodes,
        bm25_queries=args.queries,
        exec_steps=args.steps,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
