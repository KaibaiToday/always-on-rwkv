# Session 2026-12-28-061 — 真·常驻连续状态台与 `<recall>` 默认禁用决策

* **目标**：将 Gradio 在线调试页从单轮请求-响应升级为真·常驻连续 RWKV 状态循环，并依据实测现象调整记忆开关与后续路线。
* **完成内容**：
  1. 为 `web_demo.py` / `serve_gradio_demo.py` 实现逐 Token 流式输出与完整多轮原始流面板。
  2. 加固 `HFRwkv7Worker`（`fla` `Cache` CPU-GPU 双向迁移、fp32 快照与安全 `float64` 采样），新增 `AlwaysOnLiveRuntime`（`always_on/runtime/live_demo.py`），将默认模式切换为 `--mode always-on`（后台 `<env>` 心跳 + Token 边界 `<input>` 抢占 + 累积 `<think>` 思维流）。
  3. 根据实测反馈，在常驻 Demo 中默认禁用 `<recall>` 检索（保留 `--enable-recall`），并将 `<env>` 时间感对齐与 `<env>`/`<input>` 严格区分专项语料微调列入 `ROADMAP.md`，将 `<recall>` 暂缓决策记入 `DECISIONS.md`（D007）。
* **验证**：`scripts.audit_repo` 通过（`passed: true`）；`pytest -q` 全部通过（`138 passed`）；Colab L4 连续状态台实测跑通。
* **下一步**：在云端合成时间感因果对齐与 `<env>`/`<input>` 区分专项语料，开展正式增量微调与 S4 GRPO / O4 门禁评估。
