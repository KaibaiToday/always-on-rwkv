# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Phase 1（纯逻辑内核 + Mock 闭环）
* **当前焦点**：`core/state.py` + `runtime/parser.py`（Phase 1.2）
* **最近完成**：[2026-12-27-001-core-protocol-assembler.md](sessions/2026-12-27-001-core-protocol-assembler.md)（`core/protocol.py` 与 `core/assembler.py`，12 passed）
* **下一步**：实现 `core/state.py`（环形快照缓冲 + 版本校验）与 `runtime/parser.py`（流式容错段解析状态机）
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
