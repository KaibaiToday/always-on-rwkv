# Session 019 · Slice G6 50 场景评测库与自动化报告导出

* **日期**：2026-12-27
* **完成项**：
  * `always_on/eval/library.py`：实现 50 场景评测库（20 交互 + 15 沉默/流式 + 5 长程 + 9 一次性学习 + 1 投毒红队）与 `run_50_scenario_suite()` 报告导出。
  * `tests/test_scenario_library_50.py`：验证 50 场景全过并生成 Markdown/JSON 报告（含 O4 门控判定）。
* **验证**：`pytest -v` → 74 passed in 3.19s。
* **交接**：下一步进入 Slice G7（`scripts/` 云端启动与校验脚本）。
