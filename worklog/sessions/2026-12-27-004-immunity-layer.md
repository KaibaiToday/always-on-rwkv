# Session 004 · Phase 1.4 免疫层监控与 L0–L4 阶梯

* **日期**：2026-12-27
* **完成项**：
  * `always_on/immunity/monitor.py`：实现 `ImmunityMonitor`（滚动窗口 `rep4` / `novelty`、`tool_rate`、`think_leak`、`state_norm_drift`、`surprise_z` 仅告警不触发认知干预、NaN 检测与 L0–L4 升级）。
  * `always_on/immunity/ladder.py`：实现 `ImmunityLadder`（L0 调采样、L1 注入 `<env note=...>`、L2 回滚 30s 快照、L3 软重置、L4 硬重启）。
  * `tests/test_immunity.py`：新增 5 项免疫层单元测试。
* **验证**：`pytest -v` → 34 passed in 0.16s。
* **交接**：下一步进入 Slice 3（`runtime/sampling.py` + `runtime/executive.py` 闭合 Phase 1）。
