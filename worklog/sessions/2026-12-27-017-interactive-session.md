# Session 017 · Slice G4 交互式异步会话控制器与 CLI chat

* **日期**：2026-12-27
* **完成项**：
  * `always_on/runtime/session.py`：实现 `InteractiveSession`（异步步进循环与 `/status`、`/memo`、`/recall`、`/sleep`、`/quit` 运维斜杠命令，不污染 token 流）。
  * `always_on/cli.py`：新增 `chat` 子命令，支持脚本化 `--inputs` 管道交互。
  * `tests/test_interactive_session.py`：新增 2 项集成测试。
* **验证**：`pytest -v` → 72 passed in 2.77s。
* **交接**：下一步进入 Slice G5（`core/replay.py` 确定性重放与反事实分支对比）。
