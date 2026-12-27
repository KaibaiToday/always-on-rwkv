# Session 054 — Diverse T1–T5 Synthesis, S1→S3 Warm-Start & I3 Eval Suite

* **Date**: 2026-12-28
* **Scope**: `always_on/train/synth.py`, `always_on/train/lora_sft.py`, `scripts/cloud_sft_lora.py`, `scripts/eval_lora_inference.py`, `tests/test_eval_lora_inference.py`, `tests/test_lora_sft_engine.py`
* **Done**:
  * Enriched `always_on/train/synth.py` with 6–8 diverse scenarios per task type (`T1`–`T5`), all verified against I1–I8.
  * Added `--init-adapter` (`init_adapter_dir`) to `run_lora_sft_training` and `scripts/cloud_sft_lora.py` for S1 -> S2 -> S3 LoRA curriculum warm-start.
  * Upgraded `scripts/eval_lora_inference.py` with real `ForbiddenPhraseLogitsFilter` I3 logits masking, `</tool>` stopping criteria, `--base-only`, and 5-case `--suite` evaluation.
* **Verified**:
  * `.ai00-venv\Scripts\python.exe -m scripts.audit_repo` -> `"passed": true`
  * `.ai00-venv\Scripts\python.exe -m pytest -q` -> `127 passed`
* **Next**:
  * Push to GitHub and execute S1 (64 samples) -> S2 (64 samples, `--init-adapter`) -> 5-case `--suite` eval on the live Colab L4 runtime.
