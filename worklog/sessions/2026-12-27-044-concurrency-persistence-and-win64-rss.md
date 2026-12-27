# Session 044 — Concurrency/Persistence Stress Tests & Win64 RSS Fix

* **Date**: 2026-12-27
* **Scope**: `tests/test_concurrency_and_persistence.py`, `scripts/profile_local_runtime.py`
* **Done**:
  * Added `tests/test_concurrency_and_persistence.py` covering concurrent `LiveControlServer` `/input` + `/health` requests, 50x atomic `StateManager` checkpoint overwrites, and 100-entry `EpisodicLog` reload consistency.
  * Fixed 64-bit Windows `ctypes` `HANDLE` truncation in `scripts/profile_local_runtime.py:_get_rss_mb` (eliminating `0xc0000008` in `test_local_runtime_profiler_smoke`).
* **Verified**:
  * `.ai00-venv\Scripts\python.exe -m pytest -v --durations=10` -> `106 passed in 8.96s`
  * `.ai00-venv\Scripts\python.exe -m scripts.audit_repo` -> `"passed": true`
* **Next**:
  * Add `curriculum` and `gates` CLI subcommands (Slice L6) if wall-clock time < 17:38.
