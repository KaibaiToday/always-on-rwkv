# Session 2026-12-29-065 — 云端 L4 `temporal_v3` 复训与 §10.4 / O4 实测诊断

* **目标**：在 Google Colab GPU 上使用修复后的 `datasets/temporal_v3/mixed_s3_train.jsonl` 重跑 SFT + 对称 GRPO/RAFT 与 §10.4/O4 全量评估。
* **实测过程**：
  1. 连接 Colab `NVIDIA L4`（`configs/train_lora_l4.yaml`）；未挂载 Google Drive，落盘 `/content/always_on_runs/v3_silence_fix` 从基座冷启训练。
  2. LoRA SFT（`epochs=2`, `max_length=8192`, `grad_accum=2`）仅完成 `52` 步（`mean_loss=2.103965`）；3 轮实模 GRPO/RAFT `hard_gated_fraction` 由 `0.625` 升至 `0.875`（`raft_accepted=2/1/1`）。
  3. 评测：`eval_lora_inference` 单条 `protocol_valid=true`；`eval_s0_and_o4` 8 项探针 `pass_rate=0.25`（`silence_correct_rate=0.0`），`o4_memory_score=0.375 -> PROCEED_O5_L3`，`endurance_24h` `no_deadloop=true`（`rep4=0.1667`），`release_gates_10_4.passed=false`。
* **结论（D011）**：`max_length=8192` 下仅 `52` 步冷启导致 SFT 远未收敛即进入负向 GRPO；且模型在 `</think>` 后输出 `\n<tool>` 仍会触发惯性开口。
* **下一步**：热启或用 `pack_max_length=2048` 跑足 `250+` SFT 步数收敛后再开 GRPO，并收紧 `should_stop_generation` 对 `</think>\n` 的沉默截断。
