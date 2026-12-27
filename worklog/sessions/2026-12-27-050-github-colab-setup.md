# Session 050 — Colab A100 Quickstart & GitHub Publish

* **Date**: 2026-12-27
* **Scope**: `notebooks/colab_a100_quickstart.ipynb`, GitHub `KaibaiToday/always-on-rwkv`
* **Done**:
  * Created `notebooks/colab_a100_quickstart.ipynb` covering GPU check, repo clone, `[cloud-gpu,ai00,dev]` install, offline audit/tests, Drive mount + HF RWKV7-1.5B verification, S1–S3 LoRA SFT, S4/S5 GRPO+RAFT, and benchmark/ablation report export.
  * Published `master` to GitHub (`https://github.com/KaibaiToday/always-on-rwkv`).
* **Verified**:
  * `.ai00-venv\Scripts\python.exe -m scripts.audit_repo` -> `"passed": true`
  * `.ai00-venv\Scripts\python.exe -m pytest -q` -> `117 passed`
* **Next**:
  * Open the Colab notebook, select A100/L4 GPU runtime, and execute cells sequentially.
