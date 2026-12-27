# Session 020 · Slice G7 云端 A100 启动与校验脚本

* **日期**：2026-12-27
* **完成项**：
  * `scripts/verify_hf_checkpoint.py`：校验 `hf_cache/RWKV7-1.5B/` 必备文件与权重 SHA-256。
  * `scripts/cloud_sft_lora.py`：读取 `configs/train_lora_a100.yaml`，支持本地 `--dry-run` 生成 BFD 数据集与恢复清单。
  * `scripts/cloud_grpo_rollout.py`：批量可验证奖励打分脚本（支持 `--dry-run`）。
  * `tests/test_cloud_scripts_dryrun.py`：验证全部 3 个脚本的 `--dry-run` 模式。
* **验证**：`pytest -v` → 75 passed in 3.17s。
* **交接**：下一步进入 Slice G8（混合 BM25+向量检索、免疫遥测与开发者文档）。
