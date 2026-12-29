# Session 2026-12-29-067 — 低功耗节律、全参数 Group-GRPO 实测与官方语料适配器

* **目标**：实现“沉默即低功耗”（`2.5Hz` 低功耗独白，不休眠）、全参数多轮记忆 Group-GRPO、官方 RWKV/HF 语料适配器，并在常驻运行时默认禁用 `<abort/>` 主动阻断。
* **完成内容**：
  1. `always_on/runtime/live_demo.py` 接入 `Executive.current_think_hz` 自适应节律与 `_wake_event` 即时唤醒，并默认 `allow_abort_injection=False`（`Executive` 同步支持开关）。
  2. `always_on/runtime/hf_loader.py` 新增 `load_hf_model_or_adapter` 支持全参数权重与 LoRA 统一加载；`always_on/train/grpo_raft_engine.py` 新增 `--train-mode full / state-gates`、`group_size=4` 组内 DAPO+KL 与 12 项去日程偏置 `memory-rl` 课程。
  3. Colab L4 全参数 RL 实跑（`USED_RL_MODE=full`）：Round 0 `mean_reward=2.875` / `hard_gated=0.0`；纯状态无 `<recall>` 探针中模型准确回忆出 `"土豆/冻干"`、`"jfmt"`、`"9105"`；Gradio 在线台实测显示 `节律=2.5Hz(低功耗独白)`；同时发现 `lr=1.5e-5` 过大会导致 Round 2–3 出现 `<memo>` 替代 `<tool>` 的策略坍塌（D013）。
  4. 新增 `always_on/train/rwkv_corpus_adapter.py` 与 `scripts/adapt_rwkv_corpus.py`，支持将官方 RWKV `User:/Assistant:` 与 HF `messages`/`conversations` 语料转为零泄漏 Always-On SFT/RL 数据。
* **验证**：`scripts.audit_repo` 与全量 `pytest` 通过。
* **下一步**：在 `score_rl_rollout_text` 中禁止发言任务用 `<memo>` 逃避 `<tool>`，将全参 RL `lr` 降至 `3e-6` 并混入官方 RWKV 日常对话语料复跑。
