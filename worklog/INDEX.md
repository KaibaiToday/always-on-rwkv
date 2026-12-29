# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Phase 4（云端 GPU 接力与真·常驻在线运行台）
* **当前焦点**：已上线低功耗节律（2.5Hz）、全参 Group-GRPO、官方 RWKV 语料适配器并默认禁用 `<abort/>`；L4 验证纯状态可跨轮记住细节，但全参 RL 需防 `<memo>` 替代 `<tool>` 坍塌（D013）
* **最近完成**：[2026-12-29-067-full-param-grpo-rl.md](sessions/2026-12-29-067-full-param-grpo-rl.md)（D013、全参 RL + 语料适配器 + 禁用 `<abort/>`）
* **下一步**：封堵 `<memo>` 替代 `<tool>` 门控、降全参 RL 学习率至 `3e-6` 并接入官方 RWKV 日常对话语料复跑冲刺 §10.4 门禁
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
