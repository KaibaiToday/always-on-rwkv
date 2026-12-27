# Session 047 — README Refresh, Win64 RSS Baseline & Final Audit

* **Date**: 2026-12-27
* **Scope**: `always_on/README.md`, `worklog/INDEX.md`
* **Done**:
  * Verified post-Win64-fix `scripts/profile_local_runtime.py`: `process_rss_mb = 76.5 MB`, `tracemalloc_peak_mb = 38.43 MB`, `executive_steps_per_sec = 4994.4`.
  * Updated `always_on/README.md` with full CLI subcommands (`bench`, `ablation`, `curriculum`, `gates`, `run`, `chat`, `corpus`, `telemetry`, `inspect-log`, `inspect-state`), cloud GPU dry-run commands, and verified local profiling metrics.
* **Verified**:
  * `.ai00-venv\Scripts\python.exe -m scripts.audit_repo` -> `"passed": true`
  * `.ai00-venv\Scripts\python.exe -m pytest -v --durations=10` -> `109 passed`
* **Next**:
  * Cloud GPU handoff (`verify_hf_checkpoint`, S0 baseline, S1–S5 training, O4 gate evaluation).
