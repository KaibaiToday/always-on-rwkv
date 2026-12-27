# Session 028 · Slice I3 记忆层自动化消融评估器

* **日期**：2026-12-27
* **完成项**：
  * `always_on/eval/ablation.py`：实现 `run_memory_ablation()`（对比 `no_memory` vs `l1_recall_only` vs `l1_l2_full` 在 Track D 一次性学习探针上的客观得分）与 Markdown 表格渲染。
  * `tests/test_ablation.py`：验证无记忆得 0% 而 L1/L2 记忆层达 100%。
* **验证**：`pytest -v` → 86 passed in 4.77s。
* **交接**：下一步进入 Slice I4（`tests/test_rwkv_e2e_full.py` 真实 65k 词表全链路集成测试）。
