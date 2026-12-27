"""Tests for the Cloud A100 LoRA SFT engine (pure-Python + injected backend)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from always_on.train.cloud_runner import load_train_config
from always_on.train.grpo_raft_engine import parse_grpo_raft_config
from always_on.train.lora_sft import (
    apply_fla_low_smem_mode,
    build_peft_lora_kwargs,
    clamp_triton_autotuner_configs,
    compute_masked_causal_ce,
    cosine_warmup_lr,
    install_t4_rwkv7_fallback,
    parse_lora_sft_config,
    resolve_lora_target_modules,
    run_lora_sft_training,
    select_gpu_profile,
    should_use_fused_recurrent,
)
from always_on.train.sft_trainer import SFTBatch

ROOT = Path(__file__).resolve().parents[1]


class _FakeSFTBackend:
    def __init__(self) -> None:
        self.lrs: list[float] = []
        self.saved: list[tuple[Path, int]] = []
        self.flushed: bool = False

    def train_step(self, batch: SFTBatch, *, lr: float, step_idx: int) -> float:
        assert len(batch.input_ids) >= 1
        self.lrs.append(lr)
        return max(0.05, 1.5 - 0.1 * step_idx)

    def flush(self) -> bool:
        self.flushed = True
        return True

    def save_checkpoint(self, ckpt_dir: Path, step: int, meta: dict[str, Any]) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "trainer_state.json").write_text(
            json.dumps({"step": step, **meta}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.saved.append((ckpt_dir, step))


def test_parse_lora_sft_config_and_peft_kwargs() -> None:
    cfg = load_train_config(ROOT / "configs" / "train_lora_a100.yaml")
    for stage, expected_len in (("S1", 4096), ("S2", 8192), ("S3", 16384)):
        sft_cfg = parse_lora_sft_config(cfg, stage, batch_size=2, grad_accum_steps=8)
        assert sft_cfg.max_length == expected_len
        assert sft_cfg.batch_size == 2
        assert sft_cfg.grad_accum_steps == 8
        peft_kw = build_peft_lora_kwargs(sft_cfg)
        assert peft_kw["r"] == 32
        assert peft_kw["lora_alpha"] == 64
        assert peft_kw["task_type"] == "CAUSAL_LM"
        assert "receptance" in peft_kw["target_modules"]


def test_compute_masked_causal_ce_respects_loss_mask() -> None:
    logits = [
        [2.0, 0.0, 0.0],  # predicts token at pos 1 (masked out -> ignored)
        [0.0, 2.0, 0.0],  # predicts token at pos 2 (active -> target=1)
        [0.0, 0.0, 2.0],
    ]
    token_ids = [0, 2, 1]
    loss_mask = [0, 0, 1]
    ce = compute_masked_causal_ce(logits, token_ids, loss_mask)
    expected = -(2.0 - math.log(math.exp(2.0) + 2.0))
    assert abs(ce - expected) < 1e-6

    assert compute_masked_causal_ce(logits, token_ids, [0, 0, 0]) == 0.0


def test_cosine_warmup_lr_bounds() -> None:
    lr0 = cosine_warmup_lr(0, 100, 1e-4, warmup_ratio=0.1)
    lr9 = cosine_warmup_lr(9, 100, 1e-4, warmup_ratio=0.1)
    lr_end = cosine_warmup_lr(100, 100, 1e-4, warmup_ratio=0.1)
    assert 0.0 < lr0 < lr9 <= 1e-4
    assert abs(lr_end) < 1e-12


def test_run_lora_sft_training_with_backend_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "sft_run"
    backend1 = _FakeSFTBackend()
    res1 = run_lora_sft_training(
        train_config_path=ROOT / "configs" / "train_lora_a100.yaml",
        stage="S1",
        output_dir=out_dir,
        samples_per_task=2,
        batch_size=1,
        grad_accum_steps=2,
        dry_run=False,
        backend=backend1,
    )
    assert res1["dry_run"] is False
    assert res1["tokenizer"] == "rwkv"
    assert res1["tail_grad_flushed"] is True
    assert backend1.flushed is True
    assert res1["resumed_from"] is None
    assert res1["steps_completed"] >= 2
    assert Path(res1["final_checkpoint"], "trainer_state.json").exists()
    assert (out_dir / "adapter_final" / "trainer_state.json").exists()

    # Verify 65k RWKV World vocab IDs (> 255) are present in the exported dataset
    first_row = json.loads(Path(res1["manifest"]["dataset_path"]).read_text(encoding="utf-8").splitlines()[0])
    assert any(tid > 255 for tid in first_row["input_ids"])

    # Second run on same output_dir should auto-detect checkpoint-* for resume
    backend2 = _FakeSFTBackend()
    res2 = run_lora_sft_training(
        train_config_path=ROOT / "configs" / "train_lora_a100.yaml",
        stage="S1",
        output_dir=out_dir,
        samples_per_task=2,
        batch_size=1,
        grad_accum_steps=2,
        dry_run=False,
        backend=backend2,
    )
    assert res2["resumed_from"] is not None
    assert "checkpoint-" in str(res2["resumed_from"])

    # Warm-start S2 from S1's adapter_final in a fresh output directory
    out_s2 = tmp_path / "sft_s2"
    backend3 = _FakeSFTBackend()
    res3 = run_lora_sft_training(
        train_config_path=ROOT / "configs" / "train_lora_a100.yaml",
        stage="S2",
        output_dir=out_s2,
        samples_per_task=2,
        batch_size=1,
        grad_accum_steps=2,
        init_adapter_dir=out_dir / "adapter_final",
        dry_run=False,
        backend=backend3,
    )
    assert res3["init_adapter"] == str(out_dir / "adapter_final")
    assert res3["resumed_from"] == str(out_dir / "adapter_final")


def test_parse_t4_fp16_config() -> None:
    cfg = load_train_config(ROOT / "configs" / "train_lora_t4.yaml")
    s1 = parse_lora_sft_config(cfg, "S1", batch_size=1, grad_accum_steps=4)
    assert s1.dtype == "fp16"
    assert s1.lora_r == 16
    assert s1.lora_alpha == 32
    assert s1.gradient_checkpointing is True
    assert s1.max_length == 2048


def test_all_four_gpu_profiles_and_configs() -> None:
    p_t4 = select_gpu_profile("Tesla T4", vram_gb=15.0, bf16_supported=False)
    p_l4 = select_gpu_profile("NVIDIA L4", vram_gb=22.5, bf16_supported=True)
    p_a100 = select_gpu_profile("NVIDIA A100-SXM4-40GB", vram_gb=40.0, bf16_supported=True)
    p_g4 = select_gpu_profile("NVIDIA RTX PRO 6000 Blackwell", vram_gb=96.0, bf16_supported=True)

    assert (p_t4.name, p_t4.config_path) == ("T4", "configs/train_lora_t4.yaml")
    assert (p_l4.name, p_l4.config_path) == ("L4", "configs/train_lora_l4.yaml")
    assert (p_a100.name, p_a100.config_path) == ("A100", "configs/train_lora_a100.yaml")
    assert (p_g4.name, p_g4.config_path) == ("G4", "configs/train_lora_g4.yaml")

    for prof in (p_t4, p_l4, p_a100, p_g4):
        cfg = load_train_config(ROOT / prof.config_path)
        sft_cfg = parse_lora_sft_config(cfg, "S1", batch_size=prof.batch_size, grad_accum_steps=prof.grad_accum_steps)
        s4_cfg = parse_grpo_raft_config(cfg)
        assert sft_cfg.base_model == "fla-hub/rwkv7-1.5B-world"
        assert s4_cfg.max_length >= 4096


def test_resolve_lora_target_modules_fla_and_blinkdl() -> None:
    fla_names = ["model.layers.0.attn.r_proj", "model.layers.0.attn.k_proj", "model.layers.0.attn.v_proj", "model.layers.0.attn.o_proj"]
    assert resolve_lora_target_modules(fla_names, ("receptance", "key", "value", "output")) == [
        "r_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ]
    blink_names = ["rwkv.blocks.0.attention.receptance", "rwkv.blocks.0.attention.key", "rwkv.blocks.0.attention.value", "rwkv.blocks.0.attention.output"]
    assert resolve_lora_target_modules(blink_names, ("receptance", "key", "value", "output")) == [
        "receptance",
        "key",
        "value",
        "output",
    ]


def test_t4_low_smem_switches_fla_layers_to_fused_recurrent() -> None:
    assert should_use_fused_recurrent(compute_capability_major=7, shared_mem_bytes=65536) is True
    assert should_use_fused_recurrent(compute_capability_major=8, shared_mem_bytes=101376) is False

    class _Layer:
        def __init__(self, mode: str) -> None:
            self.mode = mode

    class _Cfg:
        mode = "chunk"

    class _DummyModel:
        config = _Cfg()

        def modules(self) -> list[Any]:
            return [self, _Layer("chunk"), _Layer("chunk"), _Layer("fused_recurrent")]

    m = _DummyModel()
    switched = apply_fla_low_smem_mode(m)
    assert switched == 2
    assert m.config.mode == "fused_recurrent"


def test_clamp_triton_autotuner_configs_for_t4() -> None:
    class _TritonCfg:
        def __init__(self, num_stages: int, bk: int) -> None:
            self.num_stages = num_stages
            self.kwargs = {"BT": 64, "BK": bk}

    class _Autotuner:
        def __init__(self) -> None:
            self.configs = [_TritonCfg(3, 64), _TritonCfg(4, 128), _TritonCfg(1, 32)]

    class _HeuristicsWrapper:
        def __init__(self, fn: Any) -> None:
            self.fn = fn

    tuner = _Autotuner()
    wrapped = _HeuristicsWrapper(tuner)
    patched = clamp_triton_autotuner_configs(wrapped, max_stages=1, max_block=32)
    assert patched == 3
    assert all(c.num_stages <= 1 for c in tuner.configs)
    assert all(c.kwargs["BK"] <= 32 and c.kwargs["BT"] <= 32 for c in tuner.configs)


def test_install_t4_rwkv7_fallback_patches_module() -> None:
    class _DummyMod:
        def chunk_rwkv7(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("should be replaced")

    mod = _DummyMod()
    orig = mod.chunk_rwkv7
    label = install_t4_rwkv7_fallback(None, target_modules=[mod])
    assert label in ("fla.naive_recurrent_rwkv7", "pytorch_rwkv7_fallback")
    assert mod.chunk_rwkv7 is not orig
