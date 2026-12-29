# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Phase 4（云端 GPU 接力与真·常驻在线运行台）
* **当前焦点**：Colab L4 收敛 SFT（327 步）`silence_correct_rate=1.0`，接 2 轮 GRPO/RAFT 后 `o4_memory_score=0.875`（`STAY_L1_L2`）
* **最近完成**：[2026-12-29-066-cloud-v3-converged-eval.md](sessions/2026-12-29-066-cloud-v3-converged-eval.md)（D012、SFT vs GRPO 对比实测）
* **下一步**：收紧 `concise` 长度与 `eval_s0_and_o4` 24h 目标保持探针，冲刺 §10.4 上线门禁全绿
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
