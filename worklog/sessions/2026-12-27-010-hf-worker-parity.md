# Session 010 · Phase 3.3 HFRwkv7Worker、Logits 掩码与 Parity 校验

* **日期**：2026-12-27
* **完成项**：
  * `always_on/runtime/hf_worker.py`：实现延迟导入 `torch` 的 `HFRwkv7Worker`（CPU/CUDA 双模、NLL `content_span`、fp32 快照）、`ForbiddenPhraseLogitsFilter` 与 `check_prefill_eager_parity`。
  * `tests/test_hf_worker_logic.py`：验证禁止串 logits `-inf` 掩码、NLL 精确切片与 parity 容差判定。
* **验证**：`pytest -v` → 53 passed in 1.27s。
* **交接**：Phase 3 主体完成，下一步进入 Slice D（`train/synth.py` + `train/dataset.py`）。
