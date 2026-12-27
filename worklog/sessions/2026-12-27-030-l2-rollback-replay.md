# Session 030 · Slice I5 L2 免疫回滚与事后观察重放

* **日期**：2026-12-27
* **完成项**：
  * `always_on/runtime/executive.py`：记录外部观察历史 `_obs_history`，在 L2 `rollback_snapshot` 恢复旧快照后，自动重放快照时间戳之后到达的外部观察与 `<recall>`（遵循 §7.3 & §9.3）。
  * `tests/test_rollback_replay_e2e.py`：验证快照前的旧消息不重复，快照后的消息与检索结果在回滚后被忠实重放。
* **验证**：`pytest -v` → 89 passed in 5.29s。
* **交接**：下一步进入 Slice I6（`always_on/cli.py` 扩展 `ablation` / `corpus` / `telemetry` / `bench --suite 50`）。
