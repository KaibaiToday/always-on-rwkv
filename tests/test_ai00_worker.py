"""Unit tests for Ai00HttpWorker using httpx.MockTransport."""

import json

import httpx
import pytest

from always_on.core.assembler import Utf8ByteTokenizer
from always_on.core.state import StateSnapshot
from always_on.runtime.ai00_worker import Ai00HttpWorker
from always_on.runtime.worker import SamplingConfig


def test_ai00_http_worker_capabilities_and_snapshot_guard() -> None:
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"choices": [{"text": "ok"}]}))
    worker = Ai00HttpWorker(transport=transport)
    caps = worker.capabilities
    assert caps.supports_nll is False
    assert caps.supports_state_snapshot is False
    assert caps.device == "vulkan/dx12"

    s0 = worker.initial_state()
    with pytest.raises(NotImplementedError):
        worker.snapshot(s0)
    with pytest.raises(NotImplementedError):
        worker.restore(StateSnapshot(payload={}, step=0, weight_sha="w"))
    worker.close()


def test_ai00_http_worker_prefill_step_prefetch_and_preemption_flush() -> None:
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return httpx.Response(200, json={"choices": [{"text": "ABC"}]})

    tok = Utf8ByteTokenizer()
    worker = Ai00HttpWorker(
        tokenizer=tok,
        prefetch_tokens=3,
        transport=httpx.MockTransport(handler),
    )
    sampling = SamplingConfig(temperature=0.8, top_p=0.7)

    s0 = worker.initial_state()
    pre = worker.prefill(s0, tok.encode("<think>思考"))
    assert pre.nll_mean is None
    assert pre.state.text_context == "<think>思考"

    # First step triggers 1 HTTP call and buffers 3 bytes ('A', 'B', 'C')
    r1 = worker.step(pre.state, sampling)
    assert tok.decode([r1.token_id]) == "A"
    assert len(calls) == 1

    # Second step consumes buffered 'B' without extra HTTP call
    r2 = worker.step(r1.state, sampling)
    assert tok.decode([r2.token_id]) == "B"
    assert len(calls) == 1

    # Preemption via prefill() flushes remaining buffer ('C') and appends new observation
    pre2 = worker.prefill(r2.state, tok.encode("</think><input>hi</input>"))
    assert len(pre2.state.buffer) == 0
    r3 = worker.step(pre2.state, sampling)
    assert tok.decode([r3.token_id]) == "A"
    assert len(calls) == 2
    assert "</think><input>hi</input>" in str(calls[1]["prompt"])
    worker.close()
