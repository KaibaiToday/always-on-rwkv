# Session 003 · Phase 1.3 InputBus、感知适配器与 Outbox 实现

* **日期**：2026-12-27
* **完成项**：
  * `always_on/runtime/bus.py`：实现 `ObsPriority` 与 `InputBus`（优先级堆、同源去抖合并到 `<env ch=...>`、200ms 抢占风暴限流）。
  * `always_on/perception/adapters.py`：实现 `TextAdapter`（流式分片 `final`）、`SensorAdapter`（阈值+迟滞+去抖）与 `EnvAggregator`（`dt`/`idle`/`tok`/`since_memo` 维护）。
  * `always_on/expression/outbox.py`：实现 `Outbox`（空段拦截、800 字截断、5s 幂等、间隔/每分钟限流、字符相似度去重、JSONL 审计日志）。
  * `tests/test_bus_perception_outbox.py`：新增 4 项单元测试。
* **验证**：`pytest -v` → 29 passed in 0.18s。
* **交接**：下一步进入 Slice 2（`immunity/monitor.py` + `immunity/ladder.py`）。
