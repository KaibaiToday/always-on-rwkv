# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Slice G（评测报告、云端训练启动器与 Fuzz 加固）
* **当前焦点**：`eval/report.py` + `train/cloud_runner.py` + Fuzz/AST 不变式测试
* **最近完成**：[2026-12-27-013-sleep-replay-and-full-bench.md](sessions/2026-12-27-013-sleep-replay-and-full-bench.md)（睡眠重放与 20 场景全量套件，61 passed）
* **下一步**：实现评测报告生成器（含 O4 决策点判定）、云端 A100 LoRA 启动配置与随机 Fuzz 压测
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
