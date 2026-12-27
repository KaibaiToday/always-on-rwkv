# Session 058 — Magpie LLM Corpus Synthesis (`ali/qwen4-max`, `hiyo-gpt/` Blocked)

* **Date**: 2026-12-28
* **Scope**: `always_on/train/llm_synth.py`, `scripts/synth_llm_corpus.py`, `always_on/train/lora_sft.py`, `scripts/cloud_sft_lora.py`, `tests/test_llm_corpus_synth.py`, `datasets/magpie_v1/`
* **Done**:
  * Added `--dataset-path` to `run_lora_sft_training` and `scripts/cloud_sft_lora.py` for external JSONL training.
  * Implemented `always_on/train/llm_synth.py` & `scripts/synth_llm_corpus.py` with hard `hiyo-gpt/` blocklist (`DISALLOWED_MODEL_PREFIXES`), `reasoning_effort="none"` for `ali/*`, and parallel 16-domain synthesis.
  * Synthesized `datasets/magpie_v1/` via `ali/qwen4-max`: `216` unique I1–I8 validated trajectories (`T1=64`, `T2=32`, `T3=40`, `T4=32`, `T5=48`), `131,310` total tokens (`70,997` active loss tokens), `rejected_validation=0`.
* **Verified**:
  * `.ai00-venv\Scripts\python.exe -m scripts.audit_repo` -> `"passed": true`
  * `.ai00-venv\Scripts\python.exe -m pytest -q` -> `132 passed`
* **Next**:
  * Push `datasets/magpie_v1/` to GitHub and train/evaluate S1->S2->S3 on Colab L4.
