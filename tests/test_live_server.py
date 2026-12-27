"""Integration tests for LiveControlServer (/health, /memo, /outbox, /input)."""

from pathlib import Path

import httpx

from always_on.app import build_runtime
from always_on.runtime.live_server import LiveControlServer

ROOT = Path(__file__).resolve().parents[1]


def test_live_control_server_endpoints(tmp_path: Path) -> None:
    bundle = build_runtime(
        ROOT / "configs" / "local_dev.yaml",
        backend_override="mock",
        scripted_text="思考</think><tool>收到！</tool>",
        log_dir=tmp_path / "srv_logs",
    )
    bundle.executive.boot(goal="HTTP 控制面测试", now=0.0)

    srv = LiveControlServer(bundle, host="127.0.0.1", port=0)
    srv.start()
    try:
        with httpx.Client(base_url=srv.base_url, timeout=5.0) as client:
            r_health = client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["booted"] is True

            r_in = client.post("/input", json={"text": "在吗", "final": True})
            assert r_in.status_code == 200
            assert r_in.json()["queued"] is True
            assert bundle.executive.bus.size == 1

            for i in range(1, 50):
                bundle.executive.tick_once(now=i * 0.01)

            r_out = client.get("/outbox")
            assert r_out.status_code == 200
            assert r_out.json()["delivered"] == ["收到！"]

            r_memo = client.get("/memo")
            assert r_memo.status_code == 200
            assert "目标" in r_memo.json()
    finally:
        srv.stop()
