# Session 049 — S4 GRPO + S5 RAFT Closed-Loop Engine

* **Date**: 2026-12-27
* **Scope**: `always_on/train/grpo_raft_engine.py`, `scripts/cloud_grpo_rollout.py`, `tests/test_grpo_raft_engine.py`
* **Done**:
  * Implemented `GRPORaftConfig`, `parse_grpo_raft_config`, `RolloutSample`, `GRPORolloutBackend`, `SyntheticGRPORolloutBackend`, `RoundReport`, and `run_grpo_raft_loop` closing the S4 GRPO/DAPO advantage+objective loop and S5 RAFT rejection-sampling+BFD export loop.
  * Upgraded `scripts/cloud_grpo_rollout.py` with `--config`, `--output-dir`, `--rounds`, `--raft-top-fraction`, `--raft-min-reward` while preserving `--dry-run` compatibility.
  * Added `tests/test_grpo_raft_engine.py` verifying dry-run, live-update spy backend, hard-gate rejection, JSONL roundtrip, and CLI integration.
* **Verified**:
  * `.ai00-venv\Scripts\python.exe -m pytest -v` -> `117 passed`
  * `.ai00-venv\Scripts\python.exe -m scripts.audit_repo` -> `"passed": true`
* **Next**:
  * Cloud GPU deployment & live S0–S5 execution (`verify_hf_checkpoint`, `cloud_sft_lora`, `cloud_grpo_rollout`, `always_on.cli gates`, O4 gate evaluation).
