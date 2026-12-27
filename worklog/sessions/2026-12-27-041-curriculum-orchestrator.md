# Session 041 — Unified S0–S5 Curriculum Dry-Run Orchestrator

* **Date**: 2026-12-27
* **Scope**: `always_on/train/curriculum.py`, `tests/test_curriculum_orchestrator.py`
* **Done**:
  * Implemented `CurriculumSummary` and `run_curriculum_dry_run(train_config_path)` integrating S0 (`run_full_bench`), S1–S3 (`dry_run_sft_epoch`), S4 (`compute_group_advantages`), and S5 (`select_raft_round` over `T1`–`T3`).
  * Added `tests/test_curriculum_orchestrator.py` verifying end-to-end readiness on `configs/train_lora_a100.yaml`.
* **Verified**:
  * `.ai00-venv\Scripts\python.exe -m pytest -v` -> `101 passed in 8.56s`
* **Next**:
  * Wire `BudgetController` into `Executive` and `build_runtime()` (Slice L3).
