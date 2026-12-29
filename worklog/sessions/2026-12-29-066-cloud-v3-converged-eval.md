# Session 2026-12-29-066 — 收敛 SFT（327 步）vs 定向 GRPO/RAFT 对比实测

* **目标**：在 Colab L4 上用 `datasets/temporal_v3/mixed_s3_train.jsonl` 跑足 `327` 步 SFT 收敛，再执行 2 轮定向 GRPO/RAFT，并对比 SFT 前后 §10.4 与 O4 指标。
* **完成内容**：
  1. 在 `always_on/train/grpo_raft_engine.py` 将负向 Unlikelihood 严格限定为静默误开口 `<tool>`，正向更新要求 `tags_valid=True`；在 `always_on/runtime/parser.py` 补充 `</think>\n\n` 沉默停止判定（本地 `150 passed`）。
  2. Colab L4 上运行 `327` 步 SFT（`mean_loss=1.763518`）：`silence_correct_rate` 从 `0.0` 跃升至 **`1.0`**（`meaningless_speech_rate=0.0`），`temporal_boundary_probes pass_rate=0.75`，`o4_memory_score=0.75`，`5-suite pass_rate=0.8`。
  3. 接续 2 轮定向 GRPO/RAFT：`o4_memory_score` 进一步升至 **`0.875`（`STAY_L1_L2`）**，24h `rep4` 降至 `0.0513`；`silence_correct_rate=0.75`，`5-suite pass_rate=0.8`。记录 `D012` 并更新 `ROADMAP.md`。
* **验证**：`scripts.audit_repo` 通过；`pytest -q` 150 passed；Colab L4 四阶段全量 JSON 落盘。
* **下一步**：优化 `concise` 长度收敛与 `endurance_24h` `goal_retention_rate` 探针，复跑冲刺 §10.4 全项绿灯。
