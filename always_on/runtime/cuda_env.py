"""Local/Cloud CUDA & Windows-Triton environment probe and RWKV-7 compatibility helper."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import os
import platform
import sys
import time
from typing import Any

from always_on.train.lora_sft import (
    apply_fla_low_smem_mode,
    install_t4_rwkv7_fallback,
    patch_fla_triton_configs_for_low_smem,
    select_gpu_profile,
    should_use_fused_recurrent,
)

_TRITON_CUDA_CACHE: tuple[bool, str] | None = None


@dataclass(frozen=True)
class CudaEnvReport:
    """Snapshot of Python, PyTorch, CUDA, GPU hardware, and RWKV-7 stack availability."""

    python_version: str
    platform: str
    torch_version: str | None
    cuda_available: bool
    cuda_version: str | None
    gpu_name: str
    compute_capability: str | None
    vram_gb: float | None
    bf16_supported: bool
    shared_mem_bytes: int | None
    transformers_available: bool
    peft_available: bool
    fla_available: bool
    triton_available: bool
    recommended_profile: str
    recommended_config: str
    recommended_runtime_config: str


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def probe_cuda_env() -> CudaEnvReport:
    """Inspect local CUDA/PyTorch/FLA/Triton availability without failing on CPU-only hosts."""
    py_ver = platform.python_version()
    plat = sys.platform
    transformers_ok = _has_module("transformers")
    peft_ok = _has_module("peft")
    fla_ok = _has_module("fla")
    triton_ok = _has_module("triton")

    torch_ver: str | None = None
    cuda_ok = False
    cuda_ver: str | None = None
    gpu_name = ""
    cc_str: str | None = None
    vram_gb: float | None = None
    bf16_ok = False
    smem: int | None = None

    try:
        import torch  # type: ignore[import-not-found]

        torch_ver = str(getattr(torch, "__version__", ""))
        cuda_ok = bool(torch.cuda.is_available())
        cuda_ver = getattr(torch.version, "cuda", None)
        if cuda_ok:
            gpu_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            major = getattr(props, "major", None)
            minor = getattr(props, "minor", None)
            if major is not None and minor is not None:
                cc_str = f"{major}.{minor}"
            total_mem = getattr(props, "total_memory", None)
            if total_mem is not None:
                vram_gb = round(float(total_mem) / float(1024**3), 2)
            bf16_ok = bool(torch.cuda.is_bf16_supported())
            smem = getattr(props, "shared_memory_per_block_optin", None) or getattr(
                props, "shared_memory_per_block", None
            )
    except Exception:
        pass

    if cuda_ok:
        prof = select_gpu_profile(gpu_name, vram_gb=vram_gb, bf16_supported=bf16_ok)
        rec_profile = prof.name
        rec_cfg = prof.config_path
        rec_rt = "configs/local_cuda.yaml" if (vram_gb is not None and vram_gb < 14.0) else "configs/cloud_gpu.yaml"
    else:
        rec_profile = "CPU"
        rec_cfg = "configs/local_dev.yaml"
        rec_rt = "configs/local_dev.yaml"

    return CudaEnvReport(
        python_version=py_ver,
        platform=plat,
        torch_version=torch_ver,
        cuda_available=cuda_ok,
        cuda_version=cuda_ver,
        gpu_name=gpu_name,
        compute_capability=cc_str,
        vram_gb=vram_gb,
        bf16_supported=bf16_ok,
        shared_mem_bytes=int(smem) if smem is not None else None,
        transformers_available=transformers_ok,
        peft_available=peft_ok,
        fla_available=fla_ok,
        triton_available=triton_ok,
        recommended_profile=rec_profile,
        recommended_config=rec_cfg,
        recommended_runtime_config=rec_rt,
    )


def can_run_triton_cuda(torch_mod: Any) -> tuple[bool, str]:
    """Check whether Triton JIT kernels compile and execute cleanly on CUDA."""
    if os.environ.get("ALWAYS_ON_RWKV_FORCE_TORCH_FALLBACK") == "1":
        return False, "forced_by_env"

    global _TRITON_CUDA_CACHE
    if _TRITON_CUDA_CACHE is not None:
        return _TRITON_CUDA_CACHE

    if not torch_mod or not torch_mod.cuda.is_available():
        _TRITON_CUDA_CACHE = (False, "cuda_unavailable")
        return _TRITON_CUDA_CACHE

    try:
        import triton  # type: ignore[import-not-found]
        import triton.language as tl  # type: ignore[import-not-found]

        @triton.jit
        def _add_one_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n_elements
            x = tl.load(x_ptr + offs, mask=mask)
            tl.store(out_ptr + offs, x + 1.0, mask=mask)

        x = torch_mod.zeros(16, device="cuda", dtype=torch_mod.float32)
        out = torch_mod.empty_like(x)
        _add_one_kernel[(1,)](x, out, 16, BLOCK=16)
        torch_mod.cuda.synchronize()
        if not bool(torch_mod.allclose(out, torch_mod.ones_like(out))):
            _TRITON_CUDA_CACHE = (False, "triton_output_mismatch")
        else:
            _TRITON_CUDA_CACHE = (True, "ok")
    except Exception as exc:
        _TRITON_CUDA_CACHE = (False, f"{type(exc).__name__}: {exc}")
    return _TRITON_CUDA_CACHE


def prepare_fla_rwkv7_for_device(model: Any, torch_mod: Any, device: str) -> str:
    """Ensure FLA RWKV-7 model runs cleanly on the target device, installing fallback if needed."""
    if device != "cuda":
        return "cpu"

    if os.environ.get("ALWAYS_ON_RWKV_FORCE_TORCH_FALLBACK") == "1":
        apply_fla_low_smem_mode(model)
        return install_t4_rwkv7_fallback(torch_mod)

    props = torch_mod.cuda.get_device_properties(0)
    major = getattr(props, "major", None)
    smem = getattr(props, "shared_memory_per_block_optin", None) or getattr(
        props, "shared_memory_per_block", None
    )
    if should_use_fused_recurrent(compute_capability_major=major, shared_mem_bytes=smem):
        apply_fla_low_smem_mode(model)
        patch_fla_triton_configs_for_low_smem()
        return install_t4_rwkv7_fallback(torch_mod)

    triton_ok, _reason = can_run_triton_cuda(torch_mod)
    if not triton_ok:
        apply_fla_low_smem_mode(model)
        return install_t4_rwkv7_fallback(torch_mod)

    return "triton_native"


def run_cuda_smoke_test() -> dict[str, Any]:
    """Run a fast local CUDA bf16 matmul + tiny RWKV-7 forward/backward/worker smoke test."""
    report = probe_cuda_env()
    if not report.cuda_available:
        return {
            "passed": False,
            "error": "CUDA is not available",
            "env": asdict(report),
        }

    import torch  # type: ignore[import-not-found]

    dtype = torch.bfloat16 if report.bf16_supported else torch.float16
    t0 = time.perf_counter()
    a = torch.randn((256, 256), device="cuda", dtype=dtype)
    b = torch.randn((256, 256), device="cuda", dtype=dtype)
    c = a @ b
    torch.cuda.synchronize()
    matmul_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    _ = float(c[0, 0].float().item())

    triton_ok, triton_msg = can_run_triton_cuda(torch)
    backend_mode = "triton_native" if triton_ok else "fallback_needed"
    rwkv7_smoke_passed = False
    rwkv7_error: str | None = None

    if report.fla_available:
        try:
            from fla.models.rwkv7 import RWKV7Config, RWKV7ForCausalLM  # type: ignore[import-not-found]

            from always_on.core.assembler import Utf8ByteTokenizer
            from always_on.runtime.hf_worker import HFRwkv7Worker

            cfg = RWKV7Config(
                vocab_size=256,
                hidden_size=128,
                num_hidden_layers=2,
                head_dim=64,
                intermediate_size=256,
            )
            model = RWKV7ForCausalLM(cfg).to(device="cuda", dtype=dtype)
            backend_mode = prepare_fla_rwkv7_for_device(model, torch, "cuda")

            # Forward + backward smoke
            model.train()
            inp = torch.randint(0, 256, (1, 16), device="cuda", dtype=torch.long)
            out = model(input_ids=inp, labels=inp, use_cache=False)
            out.loss.backward()
            model.zero_grad(set_to_none=True)

            # Inference + HFRwkv7Worker prefill/step/snapshot/restore smoke
            model.eval()
            tok = Utf8ByteTokenizer()
            worker = HFRwkv7Worker(model, tok, device="cuda")
            s0 = worker.initial_state()
            pre = worker.prefill(s0, [1, 2, 3, 4], content_span=(1, 3))
            snap = worker.snapshot(pre.state)
            restored = worker.restore(snap)
            from always_on.runtime.worker import SamplingConfig

            step_res = worker.step(restored, SamplingConfig(temperature=0.8, top_p=0.9))
            rwkv7_smoke_passed = isinstance(step_res.token_id, int) and pre.nll_mean >= 0.0
        except Exception as exc:
            rwkv7_error = f"{type(exc).__name__}: {exc}"
            rwkv7_smoke_passed = False
    else:
        rwkv7_error = "fla not installed"

    vram_mb = round(float(torch.cuda.max_memory_allocated(0)) / float(1024**2), 2)
    passed = report.cuda_available and (not report.fla_available or rwkv7_smoke_passed)
    return {
        "passed": passed,
        "backend_mode": backend_mode,
        "triton_cuda_ok": triton_ok,
        "triton_status": triton_msg,
        "bf16_matmul_ms": matmul_ms,
        "vram_allocated_mb": vram_mb,
        "rwkv7_smoke_passed": rwkv7_smoke_passed,
        "rwkv7_error": rwkv7_error,
        "env": asdict(report),
    }
