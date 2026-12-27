# Session 002 · Phase 1.2 StateManager 与 StreamParser 实现

* **日期**：2026-12-27
* **完成项**：
  * `always_on/core/state.py`：实现 `StateVersion`、`StateSnapshot`、`StateManager`（有界环形快照、版本校验、命名检查点内存 LRU + 磁盘落盘、`fork`）与 `replay_from_log`；更新 `always_on/runtime/worker.py` 复用 `StateSnapshot`。
  * `always_on/runtime/parser.py`：实现增量容错 `StreamParser`（`OUTSIDE / THINK / TOOL / MEMO`，支持多字节 UTF-8、I2 原子段标记、嵌套标签最外层配对、空段/`<abort/>` 处理）。
  * `tests/test_state_manager.py` & `tests/test_parser.py`：新增 13 项单元测试。
* **验证**：`pytest -v` → 25 passed in 0.16s（零警告）。
* **交接**：下一步进入 Phase 1.3（`runtime/bus.py` + `perception/` + `expression/outbox.py`）。
