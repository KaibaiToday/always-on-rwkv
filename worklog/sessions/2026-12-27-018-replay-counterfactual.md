# Session 018 · Slice G5 确定性重放与反事实分支对比

* **日期**：2026-12-27
* **完成项**：
  * `always_on/core/replay.py`：纯 Python 实现 `load_stream_events()` 与 `run_counterfactual_fork()`（从同一快照 fork 出 A/B 两条独立分支并定位首个分歧步）。
  * `tests/test_replay_and_fork.py`：新增反事实分支分歧与日志加载单元测试。
* **验证**：`pytest -v` → 73 passed in 2.83s（含 AST 零运行时依赖校验）。
* **交接**：下一步进入 Slice G6（`always_on/eval/library.py` 50 场景评测库）。
