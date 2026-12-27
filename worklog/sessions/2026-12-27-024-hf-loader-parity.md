# Session 024 · Slice H3 安全 HF 加载器与 NLL Parity 校验器

* **日期**：2026-12-27
* **完成项**：
  * `always_on/runtime/hf_loader.py`：实现 `check_hf_repo()`（缺文件快速失败）、`build_state_version_from_files()`（SHA-256 绑定）、`load_hf_worker()`（延迟导入）与 `run_worker_nll_parity()`（chunk vs token-by-token NLL 校验）。
  * `tests/test_hf_loader.py`：新增 2 项单元测试。
* **验证**：`pytest -v` → 82 passed in 3.42s。
* **交接**：下一步进入 Slice H4（`always_on/perception/stream_mux.py` 异步多源感知复用器）。
