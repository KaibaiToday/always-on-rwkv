# Session 037 · Slice K1 磁盘状态检查 checkpoint_inspector 与 CLI inspect-state

* **日期**：2026-12-27
* **完成项**：
  * `always_on/runtime/checkpoint_inspector.py`：扫描磁盘 `.meta.json` + `.state` 检查点并校验 `StateVersion` 兼容性。
  * `always_on/cli.py`：新增 `inspect-state --dir` 子命令。
  * `tests/test_checkpoint_inspector.py`：新增检查点兼容性与 CLI 单元测试。
* **验证**：`pytest -v` → 97 passed in 6.94s。
* **交接**：下一步进入 Slice K2（`always_on/train/raft_loop.py` S5 RAFT 拒绝采样迭代循环）。
