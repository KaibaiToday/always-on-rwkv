# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Phase 4（云端 GPU 接力与真·常驻在线运行台）
* **当前焦点**：已修复静默 `</think>` 掩码、统一停止边界与对称 GRPO 负样本惩罚，并导出零泄漏 `datasets/temporal_v3/mixed_s3_train.jsonl`（324 条）
* **最近完成**：[2026-12-29-064-silence-mask-and-grpo-fix.md](sessions/2026-12-29-064-silence-mask-and-grpo-fix.md)（D010、`temporal_v3`、150 passed）
* **下一步**：在云端 GPU（L4/A100/T4）或 4060 开发机上用 `datasets/temporal_v3/mixed_s3_train.jsonl` 复训 SFT + 实模 GRPO/RAFT 并重测 §10.4 门禁与 O4
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
