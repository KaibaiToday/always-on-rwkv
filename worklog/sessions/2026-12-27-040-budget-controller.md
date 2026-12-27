# Session 040 · Slice L1 每小时 Token 预算与限流控制器

* **日期**：2026-12-27
* **完成项**：
  * `always_on/runtime/budget.py`：实现 `BudgetController`（1 小时滑动窗口统计生成与注入 token 数，超限建议降频至 2.0 Hz 并触发 `<env budget="low"/>`，满 1 小时自动恢复）。
  * `tests/test_budget_controller.py`：新增限流与恢复单元测试。
* **验证**：`pytest -v` → **100 passed in 7.00s**。
* **交接**：下一步进入 Slice L2（`always_on/train/curriculum.py` S0–S5 课程学习流水线编排器）。
