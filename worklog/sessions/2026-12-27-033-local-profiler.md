# Session 033 · Slice I8 本机 CPU 性能与内存基线剖析

* **日期**：2026-12-27
* **完成项**：
  * `scripts/profile_local_runtime.py`：实测本机 `RwkvWorldTokenizer`（加载 `590.5 ms`、吞吐 `539,609.4 tok/s`）、1000 条 BM25 检索（`76.023 ms/query`）与 `Executive` 5000 步吞吐（`4,883.7 steps/s`、`tracemalloc` 峰值 `38.43 MB`），记录至 `worklog/DECISIONS.md` D004 与 `always_on/README.md`。
  * `tests/test_profiler_smoke.py`：新增剖析器冒烟测试。
* **验证**：`pytest -v` → 92 passed in 7.27s。
* **交接**：下一步进入 Slice I9（多周期长程耐力测试、边界用例全覆盖与最终回归审计）。
