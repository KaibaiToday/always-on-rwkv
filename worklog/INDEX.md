# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Slice G（交互会话控制器与工具链完善）
* **当前焦点**：`runtime/session.py` + `cli.py chat`（Slice G4）
* **最近完成**：[2026-12-27-016-fuzz-invariants.md](sessions/2026-12-27-016-fuzz-invariants.md)（Fuzz 与 AST 隔离校验，70 passed）
* **下一步**：实现异步交互会话控制器 `InteractiveSession`（含 `/status`、`/memo`、`/recall`、`/sleep`、`/quit`）与 `cli.py chat`
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
