"""True Always-On continuous RWKV state runtime for live interactive demos."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path
import re
import threading
import time
from typing import Any

from always_on.core.assembler import StreamAssembler, Tokenizer
from always_on.core.protocol import DEFAULT_SYSTEM_PROMPT
from always_on.core.state import StateManager, StateVersion
from always_on.expression.outbox import Outbox
from always_on.immunity.ladder import ImmunityLadder
from always_on.immunity.monitor import ImmunityMonitor
from always_on.memory.gate import ValueGate
from always_on.memory.log import EpisodicLog
from always_on.memory.recall import RecallEngine
from always_on.perception.adapters import EnvAggregator, TextAdapter
from always_on.runtime.bus import InputBus
from always_on.runtime.executive import Executive
from always_on.runtime.parser import StreamParser
from always_on.runtime.surprise import SurpriseGate
from always_on.runtime.worker import ModelWorker, SamplingConfig


_THOUGHT_EVENT_RE = re.compile(
    r'<env\b([^>]*)/>|<input\b[^>]*>(.*?)</input>|<think>(.*?)(?:</think>|$)',
    re.DOTALL,
)
_ATTR_T_RE = re.compile(r'\bt="([^"]*)"')
_ATTR_IDLE_RE = re.compile(r'\bidle="([^"]*)"')


def _extract_cumulative_thoughts(stream: str, max_chars: int = 8000) -> str:
    """Build a chronological thought stream across `<env>` and `<input>` time slices."""
    if "</|system|>" in stream:
        stream = stream.split("</|system|>", 1)[1]
    parts: list[str] = []
    for m in _THOUGHT_EVENT_RE.finditer(stream):
        env_attrs, input_body, think_body = m.groups()
        if env_attrs is not None:
            t_m = _ATTR_T_RE.search(env_attrs)
            idle_m = _ATTR_IDLE_RE.search(env_attrs)
            t_s = t_m.group(1) if t_m else ""
            idle_s = f" idle={idle_m.group(1)}" if idle_m else ""
            parts.append(f"── [env {t_s}{idle_s}] ──")
        elif input_body is not None:
            clean_in = " ".join(input_body.strip().split())
            if len(clean_in) > 60:
                clean_in = clean_in[:57] + "..."
            parts.append(f"── [input] {clean_in} ──")
        elif think_body is not None:
            clean_th = think_body.strip()
            if clean_th:
                parts.append(clean_th)
    joined = "\n".join(parts)
    return joined[-max_chars:] if len(joined) > max_chars else joined


class AlwaysOnLiveRuntime:
    """Runs `Executive` in a background thread over a single continuous RWKV state."""

    def __init__(
        self,
        *,
        worker: ModelWorker,
        tokenizer: Tokenizer,
        log_dir: str | Path | None = None,
        goal: str = "与用户保持自然对话；记住他关心的事；不确定时诚实说明。",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        env_period_s: float = 15.0,
        snapshot_period_s: float = 30.0,
        step_sleep_s: float = 0.002,
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_tool_tokens: int = 256,
        enable_recall: bool = False,
        adaptive_cadence: bool = True,
        think_hz: float = 12.0,
        think_hz_idle: float = 2.5,
        idle_threshold_s: float = 20.0,
        allow_abort_injection: bool = False,
    ) -> None:
        self.worker = worker
        self.tokenizer = tokenizer
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.log_path = (self.log_dir / "live_episodes.jsonl") if self.log_dir is not None else None
        self.goal = goal
        self.system_prompt = system_prompt
        self.env_period_s = float(env_period_s)
        self.snapshot_period_s = float(snapshot_period_s)
        self.step_sleep_s = float(step_sleep_s)
        self.enable_recall = bool(enable_recall)
        self.adaptive_cadence = bool(adaptive_cadence)
        self.think_hz = float(think_hz)
        self.think_hz_idle = float(think_hz_idle)
        self.idle_threshold_s = float(idle_threshold_s)
        self.allow_abort_injection = bool(allow_abort_injection)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.running = False

        self.chat_history: list[dict[str, str]] = []
        self._logs: list[str] = []
        self._decoded_chunks: list[str] = []
        self._decoded_cursor = 0
        self._step_dts: deque[float] = deque(maxlen=32)

        self.env_ticks = 0
        self.preempt_count = 0
        self.abort_count = 0
        self.tool_delivered_count = 0
        self._last_env_ts_seen = 0.0

        self._init_components(temperature=temperature, top_p=top_p, max_tool_tokens=max_tool_tokens)

    def _init_components(self, *, temperature: float, top_p: float, max_tool_tokens: int) -> None:
        if self.worker.capabilities.supports_state_snapshot:
            version = self.worker.snapshot(self.worker.initial_state()).version
        else:
            version = StateVersion(
                weight_sha=str(getattr(self.worker, "weight_sha", "mock")),
                adapter_sha=str(getattr(self.worker, "adapter_sha", "")),
                tokenizer_sha=str(getattr(self.worker, "tokenizer_sha", "rwkv-world")),
            )
        self.state_mgr = StateManager(version, ring_size=8)
        self.assembler = StreamAssembler(self.tokenizer)
        self.parser = StreamParser(self.tokenizer)
        self.bus = InputBus(min_source_interval_ms=50, max_interrupts_per_200ms=4)
        self.env_agg = EnvAggregator(start_time=time.time())
        self.outbox = Outbox(
            min_interval_s=0.5,
            max_per_minute=30,
            sink=self._on_outbox_deliver,
        )
        self.monitor = ImmunityMonitor()
        self.ladder = ImmunityLadder()
        self.sampling = SamplingConfig(
            temperature=float(temperature),
            top_p=float(top_p),
            repetition_penalty=1.08,
        )
        self.surprise_gate = SurpriseGate()
        self.episodic_log = EpisodicLog(self.log_path)
        self.recall_engine = RecallEngine(self.episodic_log, k=3, max_per_hour=1000)
        self.value_gate = ValueGate()
        self.text_adapter = TextAdapter(self.bus, src="user")
        self.executive = Executive(
            worker=self.worker,
            assembler=self.assembler,
            state_mgr=self.state_mgr,
            parser=self.parser,
            bus=self.bus,
            env_agg=self.env_agg,
            outbox=self.outbox,
            monitor=self.monitor,
            ladder=self.ladder,
            sampling=self.sampling,
            env_period_s=self.env_period_s,
            snapshot_period_s=self.snapshot_period_s,
            max_tool_tokens=max_tool_tokens,
            think_hz=self.think_hz,
            think_hz_idle=self.think_hz_idle,
            idle_threshold_s=self.idle_threshold_s,
            allow_abort_injection=self.allow_abort_injection,
            surprise_gate=self.surprise_gate,
            memory_log=self.episodic_log,
            recall_engine=self.recall_engine if self.enable_recall else None,
            value_gate=self.value_gate,
        )

    def _log(self, stage: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] [{stage}] {message}")
        if len(self._logs) > 250:
            self._logs = self._logs[-250:]

    def _on_outbox_deliver(self, text: str) -> None:
        self.chat_history.append({"role": "assistant", "content": text})
        self.tool_delivered_count += 1
        self._log("TOOL_OUT", f"主动/被动输出 len={len(text)} chars | text={text[:48]!r}")

    def _sync_decoded_stream(self) -> None:
        token_log = self.executive._token_log
        if len(token_log) < self._decoded_cursor:
            self._decoded_chunks.append("\n── [STATE RESET] ──\n")
            self._decoded_cursor = 0
        while self._decoded_cursor < len(token_log):
            ids = token_log[self._decoded_cursor]
            if ids:
                self._decoded_chunks.append(self.tokenizer.decode(ids))
            self._decoded_cursor += 1
        if len(self._decoded_chunks) > 4000:
            joined = "".join(self._decoded_chunks)[-24000:]
            self._decoded_chunks = [joined]

    def boot(self, now: float | None = None) -> None:
        """Prefill system preamble, goal, initial <env>, and open <think>."""
        with self._lock:
            ts = time.time() if now is None else now
            self.env_agg.last_env_ts = ts
            self.env_agg.last_input_ts = ts
            self.executive.boot(goal=self.goal, system_prompt=self.system_prompt, now=ts)
            self._last_env_ts_seen = self.env_agg.last_env_ts
            self._decoded_chunks.clear()
            self._decoded_cursor = 0
            self._sync_decoded_stream()
            self._log(
                "BOOT",
                f"常驻状态初始化完成 | step={self.executive.state.step} | env_period={self.env_period_s}s",
            )

    def start(self) -> None:
        """Start the background Always-On executive thread."""
        with self._lock:
            if not self.executive.booted:
                self.boot()
            self.running = True
            if self._thread is None or not self._thread.is_alive():
                self._stop_event.clear()
                self._thread = threading.Thread(target=self._run_loop, name="AlwaysOnLoop", daemon=True)
                self._thread.start()
            self._log("RESUME", "后台常驻推理循环已启动")

    def pause(self) -> None:
        """Pause background stepping while keeping RWKV recurrent state intact."""
        with self._lock:
            self.running = False
            self._log("PAUSE", f"后台常驻循环已暂停 | step={self.executive.state.step}")

    def toggle(self) -> bool:
        """Toggle running state and return new `running` flag."""
        with self._lock:
            if self.running:
                self.pause()
            else:
                self.start()
            return self.running

    def stop(self, timeout_s: float = 2.0) -> None:
        """Stop background thread cleanly."""
        self.running = False
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    def _step_locked(self, now: float) -> dict[str, Any]:
        t0 = time.perf_counter()
        info = self.executive.tick_once(now)
        self._step_dts.append(max(time.perf_counter() - t0, 1e-4))
        self._sync_decoded_stream()

        if self.env_agg.last_env_ts > self._last_env_ts_seen:
            self._last_env_ts_seen = self.env_agg.last_env_ts
            self.env_ticks += 1
            self._log("ENV", f"注入 <env> 心跳 #{self.env_ticks} | step={self.executive.state.step}")

        if info.get("preempted"):
            self.preempt_count += 1
            hits_n = self.executive.recall_hits[-1] if self.executive.recall_hits else 0
            self._log("PREEMPT", f"Token 边界抢占完成 | recall_hits={hits_n}")
        if info.get("aborted"):
            self.abort_count += 1
            self._log("ABORT", "原子段超长触发 <abort/>")
        if info.get("immunity_action"):
            self._log("IMMUNITY", f"触发免疫动作: {info['immunity_action']}")
        return info

    def step_once(self, now: float | None = None) -> dict[str, Any]:
        """Execute one synchronous executive step (useful for tests/manual stepping)."""
        with self._lock:
            ts = time.time() if now is None else now
            return self._step_locked(ts)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            did_step = False
            target_hz = self.think_hz
            in_atomic = False
            t_start = time.perf_counter()
            with self._lock:
                if self.running and self.executive.booted:
                    try:
                        info = self._step_locked(time.time())
                        target_hz = float(info.get("think_hz", self.think_hz))
                        in_atomic = self.parser.in_atomic_segment()
                        did_step = True
                    except Exception as exc:  # pragma: no cover - defensive runtime guard
                        self.running = False
                        self._log("ERROR", f"常驻循环异常已暂停: {exc!r}")
            step_elapsed = time.perf_counter() - t_start
            if (
                did_step
                and self.adaptive_cadence
                and (not in_atomic)
                and (target_hz <= self.think_hz_idle + 0.5)
            ):
                cadence_sleep = max(self.step_sleep_s, (1.0 / max(0.5, target_hz)) - step_elapsed)
                if self.env_period_s < 1.0:
                    cadence_sleep = min(cadence_sleep, max(self.step_sleep_s, self.env_period_s / 5.0))
                sleep_s = cadence_sleep
            else:
                sleep_s = self.step_sleep_s if did_step else 0.05
            self._wake_event.wait(timeout=sleep_s)
            self._wake_event.clear()

    def submit_user_message(self, text: str) -> None:
        """Enqueue a user `<input>` event to preempt the running stream at the next token boundary."""
        clean = text.strip()
        if not clean:
            return
        with self._lock:
            now = time.time()
            self.text_adapter.push_text(clean, now, final=True, needs_recall=self.enable_recall)
            self.chat_history.append({"role": "user", "content": clean})
            self._log("INPUT", f"入队 <input> 等待抢占 | text={clean[:40]!r}")
            self._wake_event.set()

    def inject_env_now(self) -> None:
        """Force an immediate `<env>` heartbeat on the next/current step."""
        with self._lock:
            now = time.time()
            self.executive._inject_env(now, note="manual_ping")
            self._last_env_ts_seen = self.env_agg.last_env_ts
            self.env_ticks += 1
            self._sync_decoded_stream()
            self._log("ENV", f"手动注入 <env> 心跳 #{self.env_ticks}")
            self._wake_event.set()

    def update_sampling(self, temperature: float, top_p: float = 0.8) -> None:
        """Update sampling hyperparameters live."""
        with self._lock:
            self.sampling.temperature = float(temperature)
            self.sampling.top_p = float(top_p)

    def reset(self, goal: str | None = None) -> None:
        """Reset RWKV continuous state and chat history while keeping L1 episodic memory."""
        with self._lock:
            if goal is not None and goal.strip():
                self.goal = goal.strip()
            self.chat_history.clear()
            self.env_ticks = 0
            self.preempt_count = 0
            self.abort_count = 0
            self.tool_delivered_count = 0
            self.boot()
            self._log("RESET", f"已重置常驻状态（保留情景记忆） | goal={self.goal!r}")

    def raw_stream_text(self, max_chars: int = 12000) -> str:
        """Return the continuous single-stream decoded text (tail-capped for UI)."""
        with self._lock:
            self._sync_decoded_stream()
            full = "".join(self._decoded_chunks)
            return full[-max_chars:] if len(full) > max_chars else full

    def logs_text(self, max_lines: int = 80) -> str:
        """Return recent structured runtime logs."""
        with self._lock:
            return "\n".join(self._logs[-max_lines:])

    def memory_markdown(self) -> str:
        """Render recent episodic memory entries as concise Markdown."""
        with self._lock:
            entries = self.episodic_log.recent(8)
            if not entries:
                return "_暂无情景记忆写入_"
            lines = [f"- `[#{e.entry_id} {e.timestamp}]` ({e.speaker}) {e.text}" for e in reversed(entries)]
            return "\n".join(lines)

    def ui_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of all Gradio UI panels."""
        with self._lock:
            stream = self.raw_stream_text()
            think_text = _extract_cumulative_thoughts(stream)

            recall_text = "（<recall> 检索已禁用）"
            if self.enable_recall:
                recall_text = "（尚未触发 <recall> 检索）"
                if "<recall " in stream:
                    tail = stream.split("<recall ")[-1]
                    recall_text = "<recall " + tail.split("</recall>")[0].strip()

            avg_dt = (sum(self._step_dts) / len(self._step_dts)) if self._step_dts else 0.0
            tok_s = round(1.0 / avg_dt, 1) if avg_dt > 0 else 0.0
            now_ts = time.time()
            lvl = self.monitor.level(now_ts).name
            cur_hz = self.executive.current_think_hz(now_ts)
            is_idle_throttled = (
                self.adaptive_cadence
                and (not self.parser.in_atomic_segment())
                and (cur_hz <= self.think_hz_idle + 0.5)
            )
            cadence_tag = f"低功耗独白 {cur_hz:.1f}Hz" if is_idle_throttled else "全速活跃"
            state_label = "运行中 (Always-On)" if self.running else "已暂停"
            status_str = (
                f"{state_label} | step={getattr(self.executive.state, 'step', 0)} | "
                f"节律={cadence_tag} | speed={tok_s} tok/s | <env>={self.env_ticks} | "
                f"抢占={self.preempt_count} | <tool>={self.tool_delivered_count} | "
                f"免疫={lvl} | 记忆={len(self.episodic_log.all_entries())}"
            )
            return {
                "running": self.running,
                "chat_history": list(self.chat_history),
                "think_text": think_text,
                "recall_text": recall_text,
                "raw_stream": stream,
                "memory_md": self.memory_markdown(),
                "status_str": status_str,
                "logs_text": self.logs_text(),
            }
