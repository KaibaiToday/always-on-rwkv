# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Phase 4（云端 GPU 接力与真·常驻在线运行台）
* **当前焦点**：`v5` 日常对话去偏 + 全参 Group-GRPO（`lr=3e-6`）实测：`5-suite 1.0 (5/5)`、纯状态跨轮记忆 `3/4` 通过、`<memo>` 劫持清零（D014）
* **最近完成**：[2026-12-29-068-v5-fullparam-rl-official-corpus.md](sessions/2026-12-29-068-v5-fullparam-rl-official-corpus.md)（D014、Colab L4 `adapter_best` + 在线 Gradio）
* **下一步**：在 RL 奖励中加入用户提问复读（echo）惩罚，微调 `silence_correct_rate` 与 §10.4 门禁全绿冲刺
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
