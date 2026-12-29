# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Phase 4（云端 GPU 接力与真·常驻在线运行台）
* **当前焦点**：已完成 Colab L4 `temporal_v3` 52 步冷启复训与 §10.4/O4 实测（D011：SFT 步数不足未收敛，待 250+ 步收敛后重跑 GRPO）
* **最近完成**：[2026-12-29-065-cloud-v3-retrain-eval.md](sessions/2026-12-29-065-cloud-v3-retrain-eval.md)（L4 实测、D011 根因诊断）
* **下一步**：用 `pack_max_length=2048`（或热启）跑足 250+ SFT 步收敛 + 收紧 `</think>\n` 沉默边界后重跑 GRPO 与 §10.4 门禁
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
