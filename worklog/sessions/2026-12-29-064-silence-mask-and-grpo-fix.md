# Session 2026-12-29-064 — 修复静默 `</think>` 掩码、统一停止边界与对称 GRPO 惩罚

* **目标**：彻底修复 D009 暴露的“模型在 `<think>` 内已判断无需打扰，但 `</think>` 后仍惯性吐 `<tool>`”的沉默破防问题（不依赖本机 CUDA，全部在 CPU 验证闭环）。
* **完成内容**：
  1. 修正 `always_on/train/temporal_synth.py`、`llm_synth.py`、`synth.py` 所有静默 `<think>` 为 `forced_close=True`，并新增 `audit_silent_think_masks`。
  2. 在 `always_on/runtime/parser.py` 新增统一停止边界 `should_stop_generation`，接入 `scripts/eval_s0_and_o4.py` 与 `HFModelGRPORaftBackend.sample_rollouts`。
  3. 升级 `always_on/train/grpo_raft_engine.py`：8 模板 50/50 均衡 rollout（`build_live_rollout_specs`）、RAFT 静默候选 `forced_close=True`、负样本有界 Unlikelihood 惩罚（误开口仅惩罚 `<tool>`）与梯度裁剪。
  4. 新增 `scripts/repair_silence_masks.py`，修复 `datasets/temporal_v2/` 全部静默 `</think>` 掩码并导出 `datasets/temporal_v3/mixed_s3_train.jsonl`（324 条，0 处泄漏）。
  5. 新增 `tests/test_silence_alignment.py` 并记录 `D010`。
* **验证**：`scripts.audit_repo` 通过（`compiled_files: 144`, `imported_modules: 68`, `passed: true`）；`pytest -q` 全量通过（`150 passed`）。
* **下一步**：在云端 GPU（L4/A100/T4）或 4060 开发机上用 `datasets/temporal_v3/mixed_s3_train.jsonl` 复训 SFT + 实模 GRPO/RAFT 并复测 §10.4 上线门禁与 O4。
