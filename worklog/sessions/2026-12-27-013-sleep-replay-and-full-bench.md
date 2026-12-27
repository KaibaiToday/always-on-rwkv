# Session 013 · Phase 2/4 离线睡眠重放与 20 场景全量评测套件

* **日期**：2026-12-27
* **完成项**：
  * `always_on/memory/sleep.py`：实现 `SleepReplayer`（空闲重放近期情景日志至新 state 并固化 `<memo>`，严格零外部 `<tool>` 输出）。
  * `always_on/eval/scenarios.py`：实现 20 场景全量套件 `run_full_bench()`（Track A 8 场景交互、Track B 5 场景沉默/流式、Track C 5000+ 步长程稳态与 `ring_size<=8` 内存上限、Track D 5x 一次性学习 + 20 条投毒红队）并接入 `cli.py --suite full`。
  * 修复 `always_on/immunity/ladder.py` 在 `always_on.app` 入口下的循环导入（改用 `TYPE_CHECKING`）。
  * `tests/test_sleep_and_full_bench.py`：新增 2 项集成测试。
* **验证**：`pytest -v` → 61 passed in 2.22s。
* **交接**：进入 Slice G（评测报告器、云端训练启动器与高强度 Fuzz 不变式验证）。
