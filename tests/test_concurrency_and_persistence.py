"""Concurrency and persistence stress tests for LiveControlServer, StateManager, and EpisodicLog."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from always_on.app import build_runtime
from always_on.core.state import StateManager, StateSnapshot, StateVersion
from always_on.memory.log import EpisodicLog
from always_on.runtime.live_server import LiveControlServer

ROOT = Path(__file__).resolve().parents[1]


def test_live_server_concurrent_input_and_health(tmp_path: Path) -> None:
    bundle = build_runtime(
        ROOT / "configs" / "local_dev.yaml",
        backend_override="mock",
        scripted_text="思考</think><tool>并发正常</tool>",
        log_dir=tmp_path / "srv_concurrent",
    )
    bundle.executive.boot(goal="并发控制面测试", now=0.0)

    srv = LiveControlServer(bundle, host="127.0.0.1", port=0)
    srv.start()
    try:
        def _worker(idx: int) -> tuple[int, int]:
            with httpx.Client(base_url=srv.base_url, timeout=5.0) as client:
                r1 = client.get("/health")
                r2 = client.post("/input", json={"text": f"msg-{idx}", "final": True})
                return r1.status_code, r2.status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, range(20)))

        assert len(results) == 20
        assert all(code1 == 200 and code2 == 200 for code1, code2 in results)
        assert bundle.executive.bus.size >= 1
    finally:
        srv.stop()


def test_state_manager_atomic_checkpoint_overwrite_stress(tmp_path: Path) -> None:
    ver = StateVersion("w1", "a1", "t1")
    mgr = StateManager(version=ver, max_named=4, disk_dir=tmp_path)

    for step in range(1, 51):
        snap = StateSnapshot(
            payload={"step": step, "note": f"checkpoint-{step}"},
            step=step,
            wall_clock=float(step) * 0.5,
            weight_sha="w1",
            adapter_sha="a1",
            tokenizer_sha="t1",
        )
        path = mgr.save_checkpoint("latest", snap, persist=True)
        assert path is not None and path.exists()

    reloaded_mgr = StateManager(version=ver, max_named=4, disk_dir=tmp_path)
    loaded = reloaded_mgr.load_checkpoint("latest")
    assert loaded.step == 50
    assert loaded.wall_clock == 25.0
    assert loaded.payload == {"step": 50, "note": "checkpoint-50"}
    assert list(tmp_path.glob("*.tmp")) == []


def test_episodic_log_reload_consistency_under_append(tmp_path: Path) -> None:
    log_path = tmp_path / "episodes_stress.jsonl"
    log = EpisodicLog(log_path)

    for i in range(1, 101):
        log.append(
            timestamp=f"10:{i // 60:02d}:{i % 60:02d}",
            kind="input",
            speaker="user",
            text=f"情景条目-{i}-关键词{i % 7}",
            surprise=2.5 + (i % 3) * 0.2,
            z_score=2.1,
            importance=2.1,
        )

    reloaded = EpisodicLog(log_path)
    entries = reloaded.all_entries()
    assert len(entries) == 100
    assert [e.entry_id for e in entries] == list(range(1, 101))
    assert entries[0].text == "情景条目-1-关键词1"
    assert entries[-1].text == "情景条目-100-关键词2"
