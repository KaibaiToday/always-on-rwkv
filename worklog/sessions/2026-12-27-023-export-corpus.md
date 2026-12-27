# Session 023 · Slice H2 训练语料导出与统计脚本

* **日期**：2026-12-27
* **完成项**：
  * `scripts/export_training_corpus.py`：支持 `rwkv`/`utf8` 分词器，生成经 I1–I8 校验的 T1–T5 语料、BFD 打包序列与 `stats.json`（含 `loss_token_ratio` 与 `packing_efficiency`）。
  * `tests/test_export_corpus.py`：验证真实 65k RWKV 分词器导出与统计。
* **验证**：`pytest -v` → 80 passed in 3.44s。
* **交接**：下一步进入 Slice H3（`always_on/runtime/hf_loader.py` 安全 HF 加载器与 parity 运行器）。
