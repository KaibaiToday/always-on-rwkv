# Session 2026-12-29-068 — `v5` 日常对话去偏 + 全参数 Group-GRPO（`lr=3e-6`）实测

* **目标**：封堵 `<memo>`/伪标签/长 `<think>` 钻空子问题，接入 `BelleGroup/train_0.5M_CN` 300 条日常中文对话适配语料，在 Colab L4 上运行 `lr=3e-6` 全参数 Group-GRPO 并重上线 Gradio。
* **完成内容**：
  1. 在 `always_on/train/grpo_raft_engine.py` 封堵非 `memo_due` 输出 `<memo>`、禁止 7 类伪标签、惩罚超长 `<think>`（>120/200 字符），新增 `load_adapted_rl_specs`（`--rl-prompts-jsonl`）与 `adapter_best` 最优轮次保存。
  2. Colab L4 上完成 `BelleGroup` 300 条转写（`0` 泄漏）+ `temporal_v3` 1 epoch 去偏微调（181 步，`mean_loss=1.186575`）+ 4 轮全参数 Group-GRPO（Round 1 `mean_reward=1.625, hard_gated=0.25` 保存 `adapter_best`）。
  3. 全量评测：`rl_eval_5suite` **`pass_rate=1.0`（5/5）**；纯状态无 `<recall>` 记忆探针 **3/4 `checklist=1.0`**（4/4 内容命中）；`eval_s0_and_o4` `pass_rate=0.625`、`o4_memory_score=0.75`。
  4. 重启 Gradio（`https://bdeca5e591e08a3d69.gradio.live`），确认 `<tool>` 恢复且无 `<memo>` 劫持与长思考胡言。记录 `D014`。
* **验证**：`scripts.audit_repo` 通过；`pytest -q` 157 passed；Colab L4 全套 JSON 与在线页验证通过。
* **下一步**：在 RL 奖励中增加用户原话回声（echo）惩罚，并继续推进 §10.4 门禁全绿冲刺。
