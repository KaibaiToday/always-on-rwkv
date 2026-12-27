# Session 055 — SFT Step Scaling, Strict I7 Eval & Live Executive Runner

* **Date**: 2026-12-28
* **Scope**: `always_on/train/lora_sft.py`, `scripts/cloud_sft_lora.py`, `scripts/eval_lora_inference.py`, `scripts/eval_live_executive.py`, `tests/test_eval_lora_inference.py`, `tests/test_eval_live_executive.py`
* **Done**:
  * Added `--epochs`, `--pack-max-length`, and `--lr` overrides to `run_lora_sft_training` and `scripts/cloud_sft_lora.py` so short S1/S2 trajectories don't collapse into 2–3 packed optimizer steps.
  * Tightened `scripts/eval_lora_inference.py` (`i7_xml_leak`, `non_trivial_tool >= 4 chars`) for honest S0 vs S2/S3 comparison.
  * Added `scripts/eval_live_executive.py` + `tests/test_eval_live_executive.py` running the full 5-layer `Executive` + `HFRwkv7Worker` closed loop.
* **Verified**:
  * `.ai00-venv\Scripts\python.exe -m scripts.audit_repo` -> `"passed": true`
  * `.ai00-venv\Scripts\python.exe -m pytest -q` -> `128 passed`
* **Next**:
  * Push to GitHub and run S0 -> S1 (64 samples, `--pack-max-length 512 --epochs 3 --lr 3e-4`) -> S2 (32x3 samples, `--pack-max-length 768 --epochs 2 --lr 2e-4`) -> S3 -> `--suite` eval -> `eval_live_executive` on L4.
