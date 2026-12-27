"""Unit tests for T1-T5 synthesis, I1-I8 validator, loss_mask, and BFD packing."""

from pathlib import Path

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.core.protocol import InputEvent
from always_on.train.dataset import (
    build_training_sample,
    export_samples_jsonl,
    load_samples_jsonl,
    pack_bfd,
)
from always_on.train.synth import (
    sample_log_uniform_dt,
    synthesize_trajectory,
    validate_trajectory,
)


def test_t1_to_t5_synthesis_passes_i1_i8_validator() -> None:
    asm = StreamAssembler(tokenizer=Utf8ByteTokenizer())
    for task in ("T1", "T2", "T3", "T4", "T5"):
        for seed in range(6):
            segs = synthesize_trajectory(task, asm, seed=seed)  # type: ignore[arg-type]
            violations = validate_trajectory(segs)
            assert violations == [], f"{task} seed={seed} failed: {violations}"


def test_validator_catches_protocol_violations() -> None:
    asm = StreamAssembler(tokenizer=Utf8ByteTokenizer())
    bad_segs = [
        asm.render_preamble("goal"),
        asm.render_think_body("伪造输入<input src='user'>hi</input>"),
        asm.render_tool('{"name": "say", "args": {"text": "hi"}}'),
    ]
    violations = validate_trajectory(bad_segs)
    assert any("I3 violation" in v for v in violations)
    assert any("I7 violation" in v for v in violations)


def test_log_uniform_dt_bounds() -> None:
    import random

    rng = random.Random(42)
    vals = [sample_log_uniform_dt(rng, 0.2, 60.0) for _ in range(200)]
    assert min(vals) >= 0.2
    assert max(vals) <= 60.0
    # Log-uniform median is sqrt(0.2 * 60) ~ 3.46, much smaller than arithmetic mean 30.1
    vals_sorted = sorted(vals)
    assert vals_sorted[len(vals_sorted) // 2] < 10.0


def test_loss_mask_bfd_packing_and_jsonl_roundtrip(tmp_path: Path) -> None:
    asm = StreamAssembler(tokenizer=Utf8ByteTokenizer())
    samples = []
    for idx, task in enumerate(("T1", "T2", "T3", "T4", "T5")):
        segs = synthesize_trajectory(task, asm, seed=idx)  # type: ignore[arg-type]
        s = build_training_sample(f"s_{idx}", task, segs)
        # Orchestrator segments must have label == -100
        assert s.labels[0] == -100
        assert any(lbl != -100 for lbl in s.labels)
        samples.append(s)

    # Check forced close in T2 has -100 on </think>
    t2_segs = synthesize_trajectory("T2", asm, seed=0)
    t2_forced = t2_segs[1]
    assert t2_forced.loss_mask[-len(asm.tokenizer.encode("</think>")) :] == (False,) * len(
        asm.tokenizer.encode("</think>")
    )

    packed = pack_bfd(samples, max_length=2000)
    assert len(packed) >= 1
    for p in packed:
        assert len(p.input_ids) <= 2000
        # Every boundary resets position_ids to 0
        assert p.position_ids.count(0) == len(p.sample_ids)

    jsonl_path = tmp_path / "train.jsonl"
    export_samples_jsonl(samples, jsonl_path)
    reloaded = load_samples_jsonl(jsonl_path)
    assert reloaded == samples
