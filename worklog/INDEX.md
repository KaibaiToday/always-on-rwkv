# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Phase 4（云端 GPU 接力与真·常驻在线运行台）
* **当前焦点**：已完成 `temporal_v2` 专项语料、云端 T4 S0→SFT→实模 GRPO/RAFT 与 O4 门禁实测（`o4_memory_score=0.625 -> PROCEED_O5_L3`）
* **最近完成**：[2026-12-29-063-temporal-corpus-cloud-s0-grpo-o4.md](sessions/2026-12-29-063-temporal-corpus-cloud-s0-grpo-o4.md)（D009、5 项套件 `pass_rate=1.0`、24h `rep4=0.1228`、145 passed）
* **下一步**：修复 `</think>` 后惯性吐 `<tool>` 的沉默破防问题，并用 `mixed_s3_train.jsonl` 复训冲刺 §10.4 上线门禁与 O5 巩固
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
