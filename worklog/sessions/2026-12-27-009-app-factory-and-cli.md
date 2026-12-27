# Session 009 · Phase 3.2 配置驱动工厂与 CLI

* **日期**：2026-12-27
* **完成项**：
  * `always_on/app.py`：实现 `build_runtime()` 与 `RuntimeBundle`，从 YAML 配置自动装配五层组件。
  * `always_on/cli.py`：实现 `python -m always_on.cli`（`bench` / `run` / `inspect-log`）。
  * `tests/test_app_cli.py`：验证 `local_dev.yaml` / `cloud_gpu.yaml` 装配及全部 CLI 子命令。
* **验证**：`pytest -v` → 51 passed。
