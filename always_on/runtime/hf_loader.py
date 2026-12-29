"""Safe HuggingFace RWKV-7 loader and ModelWorker parity runner (§2.1 & §2.3)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Sequence

from always_on.core.state import StateVersion
from always_on.runtime.hf_worker import ParityReport
from always_on.runtime.worker import ModelWorker

REQUIRED_HF_FILES: tuple[str, ...] = ("config.json", "modeling_rwkv7.py", "tokenizer.json")


@dataclass(frozen=True)
class HFRepoStatus:
    """Completeness check for a local HuggingFace RWKV-7 repository directory."""

    hf_dir: Path
    ready: bool
    missing_files: tuple[str, ...]


def check_hf_repo(hf_dir: str | Path) -> HFRepoStatus:
    root = Path(hf_dir)
    missing = tuple(name for name in REQUIRED_HF_FILES if not (root / name).exists())
    return HFRepoStatus(hf_dir=root, ready=len(missing) == 0, missing_files=missing)


def compute_short_sha(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found for SHA computation: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def build_state_version_from_files(
    *,
    weights_path: str | Path,
    tokenizer_path: str | Path,
    adapter_path: str | Path | None = None,
) -> StateVersion:
    w_sha = compute_short_sha(weights_path)
    t_sha = compute_short_sha(tokenizer_path)
    a_sha = compute_short_sha(adapter_path) if adapter_path is not None else ""
    return StateVersion(weight_sha=w_sha, adapter_sha=a_sha, tokenizer_sha=t_sha)


def load_hf_worker(
    *,
    hf_dir: str | Path,
    weights_path: str | Path,
    device: str = "cpu",
    dtype: str = "bf16",
) -> Any:
    """Safely validate repo files and construct HFRwkv7Worker (lazy torch/transformers)."""
    status = check_hf_repo(hf_dir)
    if not status.ready:
        raise FileNotFoundError(
            f"HF repo {status.hf_dir} is missing required files: {', '.join(status.missing_files)}"
        )
    w_path = Path(weights_path)
    if not w_path.exists():
        raise FileNotFoundError(f"Model weights not found: {w_path}")

    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    from always_on.runtime.hf_worker import HFRwkv7Worker

    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(str(status.hf_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(status.hf_dir),
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    ver = build_state_version_from_files(
        weights_path=w_path,
        tokenizer_path=status.hf_dir / "tokenizer.json",
    )
    return HFRwkv7Worker(
        model=model,
        tokenizer=tokenizer,
        device=device,
        weight_sha=ver.weight_sha,
        tokenizer_sha=ver.tokenizer_sha,
    )


def load_hf_hub_worker(
    *,
    model_id: str,
    tokenizer: Any,
    device: str = "cuda",
    dtype: str = "bf16",
    adapter_dir: str | Path | None = None,
) -> Any:
    """Load an HF Hub / FLA RWKV-7 model (+ optional LoRA adapter) into HFRwkv7Worker."""
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

    from always_on.runtime.cuda_env import prepare_fla_rwkv7_for_device
    from always_on.runtime.hf_worker import HFRwkv7Worker

    try:
        import fla  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        pass

    resolved_device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    if dtype == "bf16":
        torch_dtype = torch.bfloat16
    elif dtype == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    if resolved_device == "cuda":
        prepare_fla_rwkv7_for_device(base_model, torch, resolved_device)

    model: Any = base_model
    adapter_sha = ""
    if adapter_dir is not None and str(adapter_dir).strip() and Path(adapter_dir).exists():
        from peft import PeftModel  # type: ignore[import-not-found]

        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        adapter_sha = Path(adapter_dir).name

    model.to(resolved_device)
    model.eval()
    return HFRwkv7Worker(
        model=model,
        tokenizer=tokenizer,
        device=resolved_device,
        weight_sha=model_id,
        adapter_sha=adapter_sha,
        tokenizer_sha="rwkv-world",
    )


def load_hf_model_or_adapter(
    base_model_name: str,
    adapter_dir: str | Path | None,
    *,
    dtype: Any,
    device: str,
    torch_mod: Any,
    base_only: bool = False,
) -> tuple[Any, str | None]:
    """Load either a LoRA adapter over `base_model_name` or a full-parameter checkpoint directory."""
    from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]
    from always_on.runtime.cuda_env import prepare_fla_rwkv7_for_device

    try:
        import fla  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        pass

    ckpt_path = Path(adapter_dir) if (not base_only and adapter_dir) else None
    if ckpt_path is not None and ckpt_path.exists():
        if (ckpt_path / "adapter_config.json").exists():
            from peft import PeftModel  # type: ignore[import-not-found]

            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            if device == "cuda":
                prepare_fla_rwkv7_for_device(base_model, torch_mod, device)
            model: Any = PeftModel.from_pretrained(base_model, str(ckpt_path))
            used_ckpt: str | None = str(ckpt_path)
        elif (ckpt_path / "config.json").exists():
            model = AutoModelForCausalLM.from_pretrained(
                str(ckpt_path),
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            if device == "cuda":
                prepare_fla_rwkv7_for_device(model, torch_mod, device)
            used_ckpt = str(ckpt_path)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            if device == "cuda":
                prepare_fla_rwkv7_for_device(model, torch_mod, device)
            used_ckpt = None
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        if device == "cuda":
            prepare_fla_rwkv7_for_device(model, torch_mod, device)
        used_ckpt = None

    model.to(device)
    model.eval()
    return model, used_ckpt


def run_worker_nll_parity(
    worker: ModelWorker,
    token_ids: Sequence[int],
    *,
    tol: float = 1e-2,
) -> ParityReport:
    """Compare chunk-parallel prefill NLL vs token-by-token prefill NLL on a ModelWorker."""
    if not worker.capabilities.supports_nll:
        raise ValueError("Worker does not support NLL computation")

    s_chunk = worker.initial_state()
    res_chunk = worker.prefill(s_chunk, token_ids)
    nll_chunk = res_chunk.nll_per_token or []

    s_eager = worker.initial_state()
    nll_eager: list[float] = []
    for tid in token_ids:
        r = worker.prefill(s_eager, [tid])
        s_eager = r.state
        nll_eager.append((r.nll_per_token or [0.0])[0])

    max_nll_diff = max(
        (abs(a - b) for a, b in zip(nll_chunk, nll_eager)),
        default=0.0,
    )
    return ParityReport(
        max_logits_diff=0.0,
        max_nll_diff=max_nll_diff,
        passed=max_nll_diff <= tol,
        token_count=len(token_ids),
    )
