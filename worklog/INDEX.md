# Worklog Index（极简入口）

> 每次新会话**只需读取本文件与 `AGENTS.md`**；历史会话与长清单按需查阅，不默认全量加载。

* **当前阶段**：Phase 4（云端 GPU 接力与真·常驻在线运行台）
* **当前焦点**：已完成本机 Windows RTX 4060 8GB CUDA 环境适配（`.ai00-venv` Py3.12 + `torch 2.11+cu128` + `triton_native` 实测通过）
* **最近完成**：[2026-12-29-062-local-cuda-env.md](sessions/2026-12-29-062-local-cuda-env.md)（`local_cuda.yaml` / `train_lora_4060.yaml` / `cuda_env.py` / `cuda_torch` 接入，141 passed）
* **下一步**：合成时间感因果对齐（`<env>` t/dt/idle）与 `<env>`/`<input>` 严格区分专项语料，跑正式 S1+S4 GRPO 微调与 O4 门禁评估
* **索引**：
  * 完整阶段清单：[ROADMAP.md](ROADMAP.md)
  * 架构决策与踩坑：[DECISIONS.md](DECISIONS.md)
  * 会话日志目录：`worklog/sessions/`
