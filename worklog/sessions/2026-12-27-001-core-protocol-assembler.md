# Session 001 · Phase 1.1 协议与 StreamAssembler 实现

* **日期**：2026-12-27
* **完成项**：
  * `always_on/core/protocol.py`：定义 10 个 v1 标签常量、I3 禁止串、`EnvEvent`/`InputEvent`/`RecallItem`/`RecallEvent`/`ToolResultEvent` 与控制字符清洗。
  * `always_on/core/assembler.py`：实现零重型依赖 `StreamAssembler`（附 `Utf8ByteTokenizer` 测试回退），统一输出 `AssembledSegment`（含 `token_ids`、`content_span`、`loss_mask`），严格满足 I3/I5/I7/I8。
  * `tests/test_protocol_assembler.py`：新增 8 项协议与组装器单元测试。
* **验证**：`pytest -v` → 12 passed in 0.09s。
* **交接**：下一步进入 Phase 1.2（`core/state.py` 快照环与版本绑定 + `runtime/parser.py` 流式容错 Parser）。
