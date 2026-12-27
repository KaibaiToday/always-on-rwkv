# Session 011 · Phase 4.1 离线轨迹合成（T1–T5）与 BFD Packing 数据集

* **日期**：2026-12-27
* **完成项**：
  * `always_on/train/synth.py`：实现 T1–T5 确定性合成器（含 `[0.2, 60.0]` 对数均匀 `dt`/`idle`、10% 字段随机丢弃、词/句中打断切点、1/3 命中/未命中/噪声 `<recall>`）与严格 `validate_trajectory()`（I1–I8 校验）。
  * `always_on/train/dataset.py`：基于唯一 `StreamAssembler` 生成 `TrainingSample`（非模型 token 精确 `labels=-100`）、Best-Fit-Decreasing `pack_bfd()`（边界重置 `position_ids`，绝不跨 state 截断）与 JSONL 读写。
  * `tests/test_train_pipeline.py`：新增 4 项合成与打包单元测试。
* **验证**：`pytest -v` → 57 passed in 1.21s。
* **交接**：下一步进入 Slice E（`train/rewards.py` + `train/consolidate_l3.py`）。
