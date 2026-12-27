"""Cloud A100 PyTorch/PEFT masked-loss LoRA SFT engine (§10.3 & §11.3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import inspect
import json
import math
from pathlib import Path
from typing import Any, Protocol, Sequence

from always_on.core.assembler import Tokenizer, Utf8ByteTokenizer
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.train.cloud_runner import (
    CloudRunManifest,
    find_latest_checkpoint,
    load_train_config,
    prepare_cloud_bundle,
)
from always_on.train.dataset import load_samples_jsonl, pack_bfd
from always_on.train.sft_trainer import SFTBatch, collate_packed_batches


@dataclass(frozen=True)
class LoRASFTConfig:
    """Resolved LoRA SFT hyperparameters for a single curriculum stage."""

    stage: str
    base_model: str
    dtype: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...]
    learning_rate: float
    warmup_ratio: float
    epochs: int
    save_steps: int
    max_length: int
    batch_size: int
    grad_accum_steps: int
    gradient_checkpointing: bool = True


@dataclass(frozen=True)
class GPUProfile:
    """Recommended training config and batch geometry for a cloud GPU tier."""

    name: str
    config_path: str
    batch_size: int
    grad_accum_steps: int


def select_gpu_profile(
    gpu_name: str = "",
    *,
    vram_gb: float | None = None,
    bf16_supported: bool = True,
) -> GPUProfile:
    """Select the optimal training profile across G4, A100, L4, and T4 GPUs."""
    upper = gpu_name.upper()
    if not bf16_supported or "T4" in upper:
        return GPUProfile("T4", "configs/train_lora_t4.yaml", batch_size=1, grad_accum_steps=8)
    if (
        "RTX PRO 6000" in upper
        or "BLACKWELL" in upper
        or "G4" in upper
        or (vram_gb is not None and vram_gb >= 85.0)
    ):
        return GPUProfile("G4", "configs/train_lora_g4.yaml", batch_size=4, grad_accum_steps=2)
    if "A100" in upper or "H100" in upper or (vram_gb is not None and vram_gb >= 35.0):
        return GPUProfile("A100", "configs/train_lora_a100.yaml", batch_size=2, grad_accum_steps=4)
    if "L4" in upper or (vram_gb is not None and vram_gb >= 20.0):
        return GPUProfile("L4", "configs/train_lora_l4.yaml", batch_size=1, grad_accum_steps=4)
    return GPUProfile("T4", "configs/train_lora_t4.yaml", batch_size=1, grad_accum_steps=8)


class SFTTrainBackend(Protocol):
    """Pluggable training backend so local tests run without CUDA/torch."""

    def train_step(self, batch: SFTBatch, *, lr: float, step_idx: int) -> float: ...

    def flush(self) -> bool:
        if self._accum_counter % self._cfg.grad_accum_steps == 0:
            return False
        self._scaler.step(self._optimizer)
        self._scaler.update()
        self._optimizer.zero_grad(set_to_none=True)
        self._accum_counter = 0
        return True

    def save_checkpoint(self, ckpt_dir: Path, step: int, meta: dict[str, Any]) -> None: ...


def parse_lora_sft_config(
    cfg: dict[str, Any],
    stage: str,
    *,
    batch_size: int = 1,
    grad_accum_steps: int = 4,
    epochs_override: int | None = None,
    lr_override: float | None = None,
) -> LoRASFTConfig:
    """Extract validated LoRA + SFT hyperparameters from a train YAML dict."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be >= 1")

    m_cfg = cfg["model"]
    l_cfg = cfg["lora"]
    t_cfg = cfg["training"]
    curr = cfg["curriculum"]
    if stage not in curr:
        raise KeyError(f"Unknown curriculum stage: {stage!r}")
    s_cfg = curr[stage]

    return LoRASFTConfig(
        stage=stage,
        base_model=str(m_cfg["base_id"]),
        dtype=str(m_cfg.get("dtype", "bf16")),
        lora_r=int(l_cfg["r"]),
        lora_alpha=int(l_cfg["alpha"]),
        lora_dropout=float(l_cfg.get("dropout", 0.05)),
        target_modules=tuple(str(x) for x in l_cfg["target_modules"]),
        learning_rate=float(lr_override) if lr_override is not None else float(t_cfg["learning_rate"]),
        warmup_ratio=float(t_cfg.get("warmup_ratio", 0.03)),
        epochs=int(epochs_override) if epochs_override is not None else int(s_cfg.get("epochs", 1)),
        save_steps=int(t_cfg.get("save_steps", 200)),
        max_length=int(s_cfg["max_length"]),
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        gradient_checkpointing=bool(t_cfg.get("gradient_checkpointing", True)),
    )


def build_peft_lora_kwargs(
    sft_cfg: LoRASFTConfig,
    *,
    target_modules_override: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build keyword arguments compatible with `peft.LoraConfig(...)`."""
    modules = list(target_modules_override) if target_modules_override is not None else list(sft_cfg.target_modules)
    return {
        "r": sft_cfg.lora_r,
        "lora_alpha": sft_cfg.lora_alpha,
        "lora_dropout": sft_cfg.lora_dropout,
        "target_modules": modules,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }


def resolve_lora_target_modules(
    module_names: Sequence[str],
    configured: Sequence[str],
) -> list[str]:
    """Resolve configured LoRA target names against model leaf module names (supports BlinkDL & FLA)."""
    leaves = {name.split(".")[-1] for name in module_names}
    matched = [m for m in configured if m in leaves]
    if matched:
        return matched
    fla_candidates = ("r_proj", "k_proj", "v_proj", "o_proj")
    fla_matched = [m for m in fla_candidates if m in leaves]
    if fla_matched:
        return fla_matched
    return list(configured)


def should_use_fused_recurrent(
    *,
    compute_capability_major: int | None,
    shared_mem_bytes: int | None,
) -> bool:
    """Return True for Turing/older GPUs (< SM80 or < 96KB smem) where FLA chunk_dplr backward OOMs."""
    if compute_capability_major is not None and compute_capability_major < 8:
        return True
    if shared_mem_bytes is not None and shared_mem_bytes < 98304:
        return True
    return False


def apply_fla_low_smem_mode(model: Any) -> int:
    """Switch FLA RWKV7 modules from `chunk` to `fused_recurrent` to fit within 64KB shared memory."""
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "mode", None) == "chunk":
        cfg.mode = "fused_recurrent"

    switched = 0
    for mod in model.modules():
        if getattr(mod, "mode", None) == "chunk":
            mod.mode = "fused_recurrent"
            switched += 1
    return switched


def clamp_triton_autotuner_configs(
    autotuner: Any,
    *,
    max_stages: int = 1,
    max_block: int = 32,
) -> int:
    """Unwrap Triton decorator chains (`Heuristics -> Autotuner`) and clamp `num_stages` & block sizes."""
    seen: set[int] = set()
    cur = autotuner
    configs: list[Any] | None = None
    for _ in range(6):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        cand = getattr(cur, "configs", None)
        if isinstance(cand, list) and cand:
            configs = cand
            break
        cur = getattr(cur, "fn", None)

    if not configs:
        return 0

    patched = 0
    for cfg in configs:
        changed = False
        if hasattr(cfg, "num_stages") and int(cfg.num_stages) > max_stages:
            cfg.num_stages = max_stages
            changed = True
        kwargs = getattr(cfg, "kwargs", None)
        if isinstance(kwargs, dict):
            for key in ("BK", "BV", "BT", "BC"):
                if key in kwargs and int(kwargs[key]) > max_block:
                    kwargs[key] = max_block
                    changed = True
        if changed:
            patched += 1
    return patched


def patch_fla_triton_configs_for_low_smem() -> int:
    """Patch FLA DPLR/RWKV7 Triton autotuners (`num_stages=1`, block<=32) for Turing/T4 64KB smem."""
    submodules = (
        "fla.ops.generalized_delta_rule.dplr.chunk_A_bwd",
        "fla.ops.generalized_delta_rule.dplr.chunk_h_bwd",
        "fla.ops.generalized_delta_rule.dplr.chunk_o_bwd",
        "fla.ops.generalized_delta_rule.dplr.chunk_A_fwd",
        "fla.ops.generalized_delta_rule.dplr.chunk_h_fwd",
        "fla.ops.generalized_delta_rule.dplr.chunk_o_fwd",
        "fla.ops.generalized_delta_rule.dplr.chunk",
        "fla.ops.rwkv7.chunk",
    )
    total_patched = 0
    for mod_name in submodules:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for obj in vars(mod).values():
            if clamp_triton_autotuner_configs(obj, max_stages=1, max_block=32) > 0:
                total_patched += 1
    return total_patched


def make_pytorch_rwkv7_fallback(torch_mod: Any) -> tuple[Any, str]:
    """Build a differentiable pure-PyTorch RWKV-7 fallback avoiding 96KB Triton smem on T4."""
    naive_fn: Any = None
    for mod_name in ("fla.ops.rwkv7.naive", "fla.ops.rwkv7"):
        try:
            mod = importlib.import_module(mod_name)
            naive_fn = getattr(mod, "naive_recurrent_rwkv7", None)
            if naive_fn is not None:
                break
        except ImportError:
            continue

    if naive_fn is not None:
        sig = inspect.signature(naive_fn)
        supported = set(sig.parameters.keys())

        def _fla_naive_wrapper(
            r: Any,
            w: Any,
            k: Any,
            v: Any,
            a: Any,
            b: Any,
            scale: float = 1.0,
            initial_state: Any = None,
            output_final_state: bool = False,
            cu_seqlens: Any = None,
            head_first: bool = False,
            **kwargs: Any,
        ) -> Any:
            call_kw: dict[str, Any] = {}
            for name, val in (
                ("scale", scale),
                ("initial_state", initial_state),
                ("output_final_state", output_final_state),
                ("cu_seqlens", cu_seqlens),
                ("head_first", head_first),
            ):
                if name in supported:
                    call_kw[name] = val
            return naive_fn(r, w, k, v, a, b, **call_kw)

        return _fla_naive_wrapper, "fla.naive_recurrent_rwkv7"

    def _pure_torch_rwkv7(
        r: Any,
        w: Any,
        k: Any,
        v: Any,
        a: Any,
        b: Any,
        scale: float = 1.0,
        initial_state: Any = None,
        output_final_state: bool = False,
        cu_seqlens: Any = None,
        head_first: bool = False,
        **kwargs: Any,
    ) -> Any:
        torch = torch_mod
        orig_dtype = r.dtype
        if head_first:
            # [B, H, T, K] -> [B, T, H, K]
            r, w, k, v, a, b = (t.transpose(1, 2) for t in (r, w, k, v, a, b))

        bsz, seq_len, n_heads, k_dim = r.shape
        v_dim = v.shape[-1]
        state = (
            initial_state.to(torch.float32)
            if initial_state is not None
            else torch.zeros((bsz, n_heads, k_dim, v_dim), device=r.device, dtype=torch.float32)
        )
        outs: list[Any] = []
        for t in range(seq_len):
            rt = r[:, t].to(torch.float32) * scale
            wt = torch.exp(w[:, t].to(torch.float32))
            kt = k[:, t].to(torch.float32)
            vt = v[:, t].to(torch.float32)
            at = a[:, t].to(torch.float32)
            bt = b[:, t].to(torch.float32)

            # DPLR state update: S = S * exp(w) + S @ a^T @ b + k^T @ v
            sa = torch.einsum("bhkv,bhk->bhv", state, at)
            state = (
                state * wt.unsqueeze(-1)
                + torch.einsum("bhk,bhv->bhkv", bt, sa)
                + torch.einsum("bhk,bhv->bhkv", kt, vt)
            )
            ot = torch.einsum("bhkv,bhk->bhv", state, rt)
            outs.append(ot)

        out = torch.stack(outs, dim=1).to(orig_dtype)
        if head_first:
            out = out.transpose(1, 2)
        return out, (state if output_final_state else None)

    return _pure_torch_rwkv7, "pytorch_rwkv7_fallback"


def install_t4_rwkv7_fallback(
    torch_mod: Any,
    *,
    target_modules: Sequence[Any] | None = None,
) -> str:
    """Replace `chunk_rwkv7` with a T4-safe differentiable PyTorch fallback."""
    fallback_fn, label = make_pytorch_rwkv7_fallback(torch_mod)
    if target_modules is not None:
        mods = list(target_modules)
    else:
        mods = []
        for mod_name in ("fla.layers.rwkv7", "fla.ops.rwkv7", "fla.ops.rwkv7.chunk"):
            try:
                mods.append(importlib.import_module(mod_name))
            except ImportError:
                continue

    for mod in mods:
        if hasattr(mod, "chunk_rwkv7"):
            setattr(mod, "chunk_rwkv7", fallback_fn)
    return label


def cosine_warmup_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_ratio: float = 0.03,
) -> float:
    """Compute linear-warmup + cosine-decay learning rate for `step` (0-indexed)."""
    if total_steps <= 0:
        raise ValueError("total_steps must be > 0")
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if warmup_ratio > 0 else 0
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_masked_causal_ce(
    logits_seq: Sequence[Sequence[float]],
    token_ids: Sequence[int],
    loss_mask: Sequence[int],
) -> float:
    """Pure-Python shifted causal cross-entropy over positions where `loss_mask[t+1] == 1`."""
    if len(logits_seq) != len(token_ids) or len(token_ids) != len(loss_mask):
        raise ValueError("logits_seq, token_ids, and loss_mask must have equal length")
    total_nll = 0.0
    count = 0
    for t in range(len(token_ids) - 1):
        if loss_mask[t + 1] != 1:
            continue
        logits = logits_seq[t]
        target = token_ids[t + 1]
        max_l = max(logits)
        exps = [math.exp(v - max_l) for v in logits]
        sum_exp = sum(exps)
        log_prob = (logits[target] - max_l) - math.log(sum_exp)
        total_nll -= log_prob
        count += 1
    return (total_nll / count) if count > 0 else 0.0


def masked_causal_ce_torch(logits: Any, input_ids: Any, loss_mask: Any, torch_mod: Any) -> Any:
    """Vectorized PyTorch shifted cross-entropy ignoring positions where `loss_mask[:, 1:] == 0`."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = input_ids[:, 1:].contiguous()
    shift_mask = loss_mask[:, 1:].contiguous()
    masked_targets = shift_targets.masked_fill(shift_mask == 0, -100)
    return torch_mod.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        masked_targets.view(-1),
        ignore_index=-100,
    )


class _TorchPeftSFTBackend:
    """Lazy-imported PyTorch + Transformers + PEFT backend for Cloud A100 runs."""

    def __init__(self, sft_cfg: LoRASFTConfig, resume_checkpoint: str | None = None) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM
            from peft import LoraConfig, PeftModel, get_peft_model
        except ImportError as exc:
            raise SystemExit(
                f"Missing cloud GPU training dependency ({exc}). Use --dry-run locally or install `.[cloud-gpu]`."
            ) from exc

        self._torch = torch
        self._cfg = sft_cfg
        dtype = torch.bfloat16 if sft_cfg.dtype == "bf16" else torch.float16
        device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            import fla  # type: ignore[import-not-found]  # noqa: F401
        except ImportError:
            pass

        base_model = AutoModelForCausalLM.from_pretrained(
            sft_cfg.base_model,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        if device == "cuda":
            props = torch.cuda.get_device_properties(0)
            major = getattr(props, "major", None)
            smem = getattr(props, "shared_memory_per_block_optin", None) or getattr(
                props, "shared_memory_per_block", None
            )
            if should_use_fused_recurrent(compute_capability_major=major, shared_mem_bytes=smem):
                switched = apply_fla_low_smem_mode(base_model)
                patched_kernels = patch_fla_triton_configs_for_low_smem()
                fallback_name = install_t4_rwkv7_fallback(torch)
                print(
                    f"[lora_sft] Low shared-memory GPU (SM {major}, smem={smem}B): "
                    f"switched {switched} RWKV7 layers, patched {patched_kernels} Triton tuners, "
                    f"installed {fallback_name}"
                )

        if sft_cfg.gradient_checkpointing:
            if hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()

        if resume_checkpoint:
            self._model = PeftModel.from_pretrained(base_model, resume_checkpoint, is_trainable=True)
        else:
            resolved_targets = resolve_lora_target_modules(
                [name for name, _ in base_model.named_modules()],
                sft_cfg.target_modules,
            )
            lora_cfg = LoraConfig(**build_peft_lora_kwargs(sft_cfg, target_modules_override=resolved_targets))
            self._model = get_peft_model(base_model, lora_cfg)

        self._model.to(device)
        self._model.train()
        self._device = device
        self._dtype = dtype
        self._use_fp16_scaler = device == "cuda" and sft_cfg.dtype == "fp16"
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self._scaler = torch.amp.GradScaler("cuda", enabled=self._use_fp16_scaler)
        else:
            self._scaler = torch.cuda.amp.GradScaler(enabled=self._use_fp16_scaler)
        self._optimizer = torch.optim.AdamW(self._model.parameters(), lr=sft_cfg.learning_rate)
        self._accum_counter = 0

    def train_step(self, batch: SFTBatch, *, lr: float, step_idx: int) -> float:
        torch = self._torch
        for pg in self._optimizer.param_groups:
            pg["lr"] = lr

        input_ids = torch.tensor(batch.input_ids, dtype=torch.long, device=self._device)
        labels = torch.tensor(batch.labels, dtype=torch.long, device=self._device)
        loss_mask = (labels != -100).to(dtype=torch.long)
        attention_mask = torch.tensor(batch.attention_mask, dtype=torch.long, device=self._device)

        if self._device == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=self._dtype):
                outputs = self._model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                loss = masked_causal_ce_torch(outputs.logits, input_ids, loss_mask, torch)
        else:
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            loss = masked_causal_ce_torch(outputs.logits, input_ids, loss_mask, torch)

        scaled_loss = loss / float(self._cfg.grad_accum_steps)
        self._scaler.scale(scaled_loss).backward()
        self._accum_counter += 1

        if self._accum_counter % self._cfg.grad_accum_steps == 0:
            self._scaler.step(self._optimizer)
            self._scaler.update()
            self._optimizer.zero_grad(set_to_none=True)

        return float(loss.detach().cpu().item())

    def flush(self) -> bool:
        if self._accum_counter % self._cfg.grad_accum_steps == 0:
            return False
        self._scaler.step(self._optimizer)
        self._scaler.update()
        self._optimizer.zero_grad(set_to_none=True)
        self._accum_counter = 0
        return True

    def save_checkpoint(self, ckpt_dir: Path, step: int, meta: dict[str, Any]) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(ckpt_dir))
        (ckpt_dir / "trainer_state.json").write_text(
            json.dumps({"step": step, **meta}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def run_lora_sft_training(
    *,
    train_config_path: str | Path,
    stage: str,
    output_dir: str | Path,
    samples_per_task: int = 4,
    batch_size: int = 1,
    grad_accum_steps: int = 4,
    tokenizer_kind: str = "rwkv",
    vocab_path: str | Path = "assets/tokenizer/rwkv_vocab_v20230424.json",
    init_adapter_dir: str | Path | None = None,
    epochs_override: int | None = None,
    pack_max_length_override: int | None = None,
    lr_override: float | None = None,
    dataset_path: str | Path | None = None,
    dry_run: bool = False,
    backend: SFTTrainBackend | None = None,
) -> dict[str, Any]:
    """Prepare BFD-packed dataset and run (or dry-run) masked-loss LoRA SFT."""
    cfg = load_train_config(train_config_path)
    sft_cfg = parse_lora_sft_config(
        cfg,
        stage,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        epochs_override=epochs_override,
        lr_override=lr_override,
    )
    if dataset_path is not None:
        ext_ds = Path(dataset_path)
        if not ext_ds.exists():
            raise FileNotFoundError(f"External dataset not found: {ext_ds}")
        samples = load_samples_jsonl(ext_ds)
        ckpt_dir = Path(output_dir) / "checkpoints" / stage.lower()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        manifest = CloudRunManifest(
            stage=stage,
            base_model=sft_cfg.base_model,
            packing=str(cfg.get("training", {}).get("packing", "bfd")),
            wrapped_packing=bool(cfg.get("training", {}).get("wrapped_packing", False)),
            max_length=sft_cfg.max_length,
            sample_count=len(samples),
            packed_count=len(pack_bfd(samples, max_length=sft_cfg.max_length)),
            dataset_path=str(ext_ds),
            checkpoint_dir=str(ckpt_dir),
            resume_checkpoint=find_latest_checkpoint(ckpt_dir),
        )
    else:
        tok: Tokenizer
        if tokenizer_kind == "rwkv":
            v_path = Path(vocab_path)
            if not v_path.exists():
                raise FileNotFoundError(f"RWKV vocab file not found: {v_path}")
            tok = RwkvWorldTokenizer(v_path)
        elif tokenizer_kind == "utf8":
            tok = Utf8ByteTokenizer()
        else:
            raise ValueError(f"Unsupported tokenizer_kind: {tokenizer_kind!r}")

        manifest = prepare_cloud_bundle(
            train_config_path=train_config_path,
            stage=stage,
            output_dir=output_dir,
            samples_per_task=samples_per_task,
            tokenizer=tok,
        )
    peft_kwargs = build_peft_lora_kwargs(sft_cfg)

    effective_resume = manifest.resume_checkpoint
    if effective_resume is None and init_adapter_dir is not None and Path(init_adapter_dir).exists():
        effective_resume = str(init_adapter_dir)

    result: dict[str, Any] = {
        "manifest": asdict(manifest),
        "sft_config": asdict(sft_cfg),
        "peft_lora_kwargs": peft_kwargs,
        "tokenizer": tokenizer_kind,
        "dry_run": dry_run,
        "init_adapter": str(init_adapter_dir) if init_adapter_dir else None,
        "resumed_from": effective_resume,
    }
    if dry_run:
        return result

    samples = load_samples_jsonl(manifest.dataset_path)
    pack_len = (
        min(sft_cfg.max_length, int(pack_max_length_override))
        if pack_max_length_override is not None
        else sft_cfg.max_length
    )
    packed = pack_bfd(samples, max_length=pack_len)
    batches = collate_packed_batches(packed, batch_size=sft_cfg.batch_size)
    if not batches:
        raise ValueError("No SFT batches produced for training")

    active_backend: SFTTrainBackend = (
        backend
        if backend is not None
        else _TorchPeftSFTBackend(sft_cfg, resume_checkpoint=effective_resume)
    )

    total_steps = max(1, sft_cfg.epochs * len(batches))
    ckpt_root = Path(manifest.checkpoint_dir)
    losses: list[float] = []
    global_step = 0

    for _epoch in range(sft_cfg.epochs):
        for batch in batches:
            lr = cosine_warmup_lr(
                global_step,
                total_steps,
                sft_cfg.learning_rate,
                sft_cfg.warmup_ratio,
            )
            loss_val = active_backend.train_step(batch, lr=lr, step_idx=global_step)
            losses.append(loss_val)
            global_step += 1
            if sft_cfg.save_steps > 0 and global_step % sft_cfg.save_steps == 0:
                active_backend.save_checkpoint(
                    ckpt_root / f"checkpoint-{global_step}",
                    global_step,
                    {"stage": stage, "mean_loss": round(sum(losses) / len(losses), 6)},
                )

    flushed = bool(active_backend.flush()) if hasattr(active_backend, "flush") else False
    final_ckpt = ckpt_root / f"checkpoint-{global_step}"
    mean_loss = round(sum(losses) / len(losses), 6)
    active_backend.save_checkpoint(
        final_ckpt,
        global_step,
        {"stage": stage, "mean_loss": mean_loss},
    )
    active_backend.save_checkpoint(
        Path(output_dir) / "adapter_final",
        global_step,
        {"stage": stage, "mean_loss": mean_loss},
    )

    result.update(
        {
            "steps_completed": global_step,
            "mean_loss": mean_loss,
            "tail_grad_flushed": flushed,
            "final_checkpoint": str(final_ckpt),
        }
    )
    return result
