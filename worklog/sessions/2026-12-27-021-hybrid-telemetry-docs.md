# Session 021 · Slice G8 混合检索、免疫遥测与开发者文档

* **日期**：2026-12-27
* **完成项**：
  * `always_on/memory/hybrid_recall.py`：实现 `HybridRecallEngine`（BM25 + 可注入向量检索的 RRF 融合，严格返回 I8 原文）。
  * `always_on/immunity/telemetry.py`：实现 `TelemetryLogger` 与 `summarize_telemetry()`。
  * `always_on/README.md`：编写模块总览与本地/云端常用命令速查。
  * `tests/test_hybrid_recall.py` & `tests/test_telemetry.py`：新增 2 项单元测试。
* **验证**：`pytest -v --durations=10` → 77 passed in 3.20s。
* **交接**：检查当前时间；若未到 17:38 则继续补充工程化加固或端到端联调脚本。
