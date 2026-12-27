# Session 027 · Slice I2 云端 SFT/LoRA 训练器与本地批次 Dry-Run 校验

* **日期**：2026-12-27
* **完成项**：
  * `always_on/train/sft_trainer.py`：实现 `collate_packed_batches()`（padding 自动置 `labels=-100`）、`dry_run_sft_epoch()`（零 GPU 验证 S1/S2 打包与边界重置）与 `build_peft_lora_config()`。
  * `tests/test_sft_trainer_dryrun.py`：验证 S1/S2 批次组装与 loss mask。
* **验证**：`pytest -v` → 85 passed in 5.02s。
* **交接**：下一步进入 Slice I3（`always_on/eval/ablation.py` 记忆层消融对比评估）。
