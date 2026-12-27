# Session 045 — CLI `curriculum` & `gates` Subcommands

* **Date**: 2026-12-27
* **Scope**: `always_on/cli.py`, `tests/test_cli_curriculum_and_gates.py`
* **Done**:
  * Added `curriculum` CLI subcommand running `run_curriculum_dry_run` and emitting JSON readiness summary across S0–S5.
  * Added `gates` CLI subcommand running `run_50_scenario_suite` + `evaluate_release_gates` (§10.4) and emitting JSON gate verdicts.
  * Added `tests/test_cli_curriculum_and_gates.py`.
* **Verified**:
  * `.ai00-venv\Scripts\python.exe -m pytest -v` -> `108 passed`
  * `.ai00-venv\Scripts\python.exe -m scripts.audit_repo` -> `"passed": true`
* **Next**:
  * Add 24h clock-accelerated endurance & budget recovery test (Slice L7) if wall-clock time < 17:38.
