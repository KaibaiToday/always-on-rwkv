# Session 2026-12-29-062 — 本机 Windows RTX 4060 8GB CUDA 环境适配

* **目标**：为本机（`NVIDIA GeForce RTX 4060 Laptop GPU` 8GB, SM 8.9, 原生 `bf16`）建立原生 CUDA 运行与 8GB 轻量训练环境，同时保持零 GPU 单元测试与云端配置不受影响。
* **完成内容**：
  1. 使用 `uv` 重建 Python 3.12.16 `.ai00-venv`，安装 `torch==2.11.0+cu128`、`flash-linear-attention==0.6.2`、`triton-windows==3.9.0.post30`、`transformers==5.27.1`、`peft==0.22.0`、`trl==1.20.0`、`gradio==6.34.0`。
  2. 新增 `configs/local_cuda.yaml`、`configs/train_lora_4060.yaml`，并在 `always_on/train/lora_sft.py` 的 `select_gpu_profile` 中新增 `RTX4060` 档位。
  3. 新增 `always_on/runtime/cuda_env.py`（`probe_cuda_env` / `can_run_triton_cuda` / `prepare_fla_rwkv7_for_device` / `run_cuda_smoke_test`）与 `scripts/check_cuda_env.py`，并接入 `lora_sft.py`、`web_demo.py`、`eval_live_executive.py`、`eval_lora_inference.py`、`eval_hf_parity.py`。
  4. 在 `always_on/runtime/hf_loader.py` 新增 `load_hf_hub_worker`，在 `always_on/app.py` 接入 `cuda_torch`/`cpu_torch` 后端；更新 `AGENTS.md` §2 与 `worklog/DECISIONS.md`（D008）。
* **验证**：`scripts.check_cuda_env --smoke-gpu` 通过（`backend_mode: triton_native`, `triton_cuda_ok: true`, `rwkv7_smoke_passed: true`）；`scripts.audit_repo` 通过（`configs_validated: 5`, `passed: true`）；`pytest -q` 全量通过（`141 passed`）；`cloud_sft_lora --config configs/train_lora_4060.yaml --dry-run` 正常退出。
* **下一步**：合成 `<env>` 时间感因果对齐（`t` / `dt` / `idle`）与 `<env>`/`<input>` 区分专项语料，并在本地 4060 或云端 L4/A100 跑增量微调与评测。
