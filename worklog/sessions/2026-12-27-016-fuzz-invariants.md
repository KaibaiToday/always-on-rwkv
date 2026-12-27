# Session 016 · Slice G3 Fuzz 压测与 AST 架构隔离校验

* **日期**：2026-12-27
* **完成项**：
  * `tests/test_protocol_fuzz_invariants.py`：
    * AST 静态检查确认 `always_on/core/*.py` 零导入 `always_on.runtime` / `torch` / `transformers` / `httpx`。
    * 300 轮 `StreamParser` 随机字节/残缺标签/嵌套/`<abort/>` Fuzz 压测。
    * 10,000 token `ImmunityMonitor` + `StateManager(ring_size=8)` 有界内存压测。
    * 300 轮 `Outbox` 限流与长度上限 Fuzz 验证。
    * 200 轮 `RwkvWorldTokenizer` 混合中英/符号/Emoji 往返 Fuzz 验证。
* **验证**：`pytest -v` → 70 passed in 2.51s。
* **交接**：下一步进入 Slice G4（`always_on/runtime/session.py` + `cli.py chat`）。
