"""Unit tests for CUDA environment probing, RTX 4060 profile selection, and fallback wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from always_on.app import build_runtime
from always_on.config import load_config
from always_on.runtime.cuda_env import CudaEnvReport, prepare_fla_rwkv7_for_device, probe_cuda_env
from always_on.train.cloud_runner import load_train_config
from always_on.train.lora_sft import parse_lora_sft_config, select_gpu_profile

ROOT = Path(__file__).resolve().parents[1]


def test_probe_cuda_env_returns_valid_report() -> None:
    rep = probe_cuda_env()
    assert isinstance(rep, CudaEnvReport)
    assert rep.python_version
    assert rep.platform
    assert rep.recommended_config.endswith(".yaml")
    assert rep.recommended_runtime_config.endswith(".yaml")


def test_select_gpu_profile_rtx_4060_and_configs() -> None:
    prof = select_gpu_profile("NVIDIA GeForce RTX 4060 Laptop GPU", vram_gb=8.0, bf16_supported=True)
    assert prof.name == "RTX4060"
    assert prof.config_path == "configs/train_lora_4060.yaml"
    assert prof.batch_size == 1
    assert prof.grad_accum_steps == 8

    train_cfg = load_train_config(ROOT / prof.config_path)
    s1 = parse_lora_sft_config(
        train_cfg, "S1", batch_size=prof.batch_size, grad_accum_steps=prof.grad_accum_steps
    )
    assert s1.dtype == "bf16"
    assert s1.lora_r == 8
    assert s1.max_length == 1024

    rt_cfg = load_config(ROOT / "configs" / "local_cuda.yaml")
    assert rt_cfg["worker"]["backend"] == "cuda_torch"
    assert rt_cfg["state"]["ring_size"] == 16

    bundle = build_runtime(
        ROOT / "configs" / "local_cuda.yaml",
        backend_override="mock",
        scripted_text="思考</think><tool>你好</tool>",
    )
    assert bundle.executive.state_mgr.ring_size == 16


def test_prepare_fla_rwkv7_force_torch_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Layer:
        def __init__(self) -> None:
            self.mode = "chunk"

    class _Cfg:
        mode = "chunk"

    class _DummyModel:
        config = _Cfg()

        def modules(self) -> list[Any]:
            return [self, _Layer()]

    assert prepare_fla_rwkv7_for_device(_DummyModel(), None, "cpu") == "cpu"

    monkeypatch.setenv("ALWAYS_ON_RWKV_FORCE_TORCH_FALLBACK", "1")
    model = _DummyModel()
    mode = prepare_fla_rwkv7_for_device(model, None, "cuda")
    assert mode in ("fla.naive_recurrent_rwkv7", "pytorch_rwkv7_fallback")
    assert model.config.mode == "fused_recurrent"
