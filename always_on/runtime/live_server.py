"""Lightweight stdlib HTTP control & status server for local runtime inspection."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any

from always_on.app import RuntimeBundle


class LiveControlServer:
    """Exposes /health, /memo, /outbox, and POST /input over stdlib ThreadingHTTPServer."""

    def __init__(
        self,
        bundle: RuntimeBundle,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.bundle = bundle
        self._lock = threading.Lock()
        self._start_time = time.monotonic()

        server_self = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                _ = (format, args)

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                now = time.monotonic() - server_self._start_time
                with server_self._lock:
                    if self.path == "/health":
                        ex = server_self.bundle.executive
                        m = ex.monitor.metrics(now)
                        self._send_json(
                            200,
                            {
                                "booted": ex.booted,
                                "step": getattr(ex.state, "step", 0),
                                "parser_state": ex.parser.state.value,
                                "bus_size": ex.bus.size,
                                "rep4": round(m.rep4, 4),
                                "novelty": round(m.novelty, 4),
                                "think_leak": round(m.think_leak, 4),
                            },
                        )
                    elif self.path == "/memo":
                        self._send_json(200, server_self.bundle.memo_store.latest)
                    elif self.path == "/outbox":
                        self._send_json(200, {"delivered": server_self.bundle.outbox.delivered_history})
                    else:
                        self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/input":
                    self._send_json(404, {"error": "not_found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                text = str(data.get("text", ""))
                final = bool(data.get("final", True))
                now = time.monotonic() - server_self._start_time
                with server_self._lock:
                    ev = server_self.bundle.text_adapter.push_text(text, now=now, final=final)
                self._send_json(200, {"queued": True, "event_id": ev.event_id})

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        host = str(self._httpd.server_address[0])
        return f"http://{host}:{self.port}"

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
