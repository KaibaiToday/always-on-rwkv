"""Synthesize specialized temporal causal & <env>/<input> boundary corpus via Magpie API."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import threading
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.train.dataset import TrainingSample, build_training_sample, export_samples_jsonl, load_samples_jsonl
from always_on.train.llm_synth import (
    QuotaExhaustedError,
    call_openai_compat,
    parse_llm_json_array,
    validate_model_id,
)
from always_on.train.temporal_synth import (
    CATEGORY_TO_TASK,
    TemporalCategory,
    build_temporal_prompt,
    generate_fallback_temporal_specs,
    temporal_spec_to_segments,
)
from scripts.synth_llm_corpus import DOMAINS


def _synth_batch(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    verify_ssl: bool,
    category: TemporalCategory,
    domain: str,
    count: int,
    seed_base: int,
    vocab_path: str | Path,
) -> tuple[list[TrainingSample], int]:
    prompt = build_temporal_prompt(category, domain, count)
    raw = call_openai_compat(
        base_url,
        model,
        prompt,
        api_key=api_key,
        verify_ssl=verify_ssl,
    )
    specs = parse_llm_json_array(raw)
    tok = RwkvWorldTokenizer(vocab_path)
    asm = StreamAssembler(tok)
    task_type = CATEGORY_TO_TASK[category]

    samples: list[TrainingSample] = []
    rejected = 0
    for idx, spec in enumerate(specs):
        seed = seed_base + idx
        try:
            segs = temporal_spec_to_segments(category, spec, asm, seed=seed)
            samples.append(build_training_sample(f"tmp_{category}_{seed}", task_type, segs))
        except Exception:
            rejected += 1
    return samples, rejected


def run_temporal_corpus_synthesis(
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    verify_ssl: bool = True,
    output_dir: str | Path = "datasets/temporal_v2",
    mix_with: str | Path | None = "datasets/magpie_v1/s3_train.jsonl",
    vocab_path: str | Path = "assets/tokenizer/rwkv_vocab_v20230424.json",
    temporal_count: int = 54,
    boundary_count: int = 54,
    honesty_count: int = 24,
    batch_size: int = 6,
    workers: int = 4,
) -> dict[str, Any]:
    """Synthesize temporal_causal / env_input_boundary / no_recall_honesty corpus with quota guard."""
    validate_model_id(model)
    resolved_key = api_key if api_key is not None else os.environ.get("MAGPIE_API_KEY")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    targets: dict[TemporalCategory, int] = {
        "temporal_causal": temporal_count,
        "env_input_boundary": boundary_count,
        "no_recall_honesty": honesty_count,
    }
    jobs: list[tuple[TemporalCategory, str, int, int]] = []
    seed_cursor = 0
    for cat, target_n in targets.items():
        rem = target_n
        d_idx = 0
        while rem > 0:
            ask_n = min(batch_size, rem)
            domain = DOMAINS[(d_idx + hash(cat)) % len(DOMAINS)]
            jobs.append((cat, domain, ask_n, seed_cursor))
            seed_cursor += ask_n + 10
            rem -= ask_n
            d_idx += 1

    by_cat: dict[TemporalCategory, list[TrainingSample]] = {
        "temporal_causal": [],
        "env_input_boundary": [],
        "no_recall_honesty": [],
    }
    seen_hashes: set[str] = set()
    lock = threading.Lock()
    stop_event = threading.Event()
    stopped_early_reason: str | None = None
    rejected_total = 0
    dedup_dropped = 0
    errors: list[str] = []

    def _run_job(job: tuple[TemporalCategory, str, int, int]) -> tuple[TemporalCategory, list[TrainingSample], int]:
        if stop_event.is_set():
            return job[0], [], 0
        cat, dom, cnt, s_base = job
        samples, rej = _synth_batch(
            base_url=base_url,
            model=model,
            api_key=resolved_key,
            verify_ssl=verify_ssl,
            category=cat,
            domain=dom,
            count=cnt,
            seed_base=s_base,
            vocab_path=vocab_path,
        )
        return cat, samples, rej

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_job, job) for job in jobs]
        done_n = 0
        for fut in as_completed(futs):
            done_n += 1
            try:
                cat, batch_samples, rej = fut.result()
            except QuotaExhaustedError as exc:
                stop_event.set()
                stopped_early_reason = "quota_exhausted"
                errors.append(str(exc))
                for pending in futs:
                    pending.cancel()
                break
            except Exception as exc:
                errors.append(str(exc))
                continue

            with lock:
                rejected_total += rej
                for s in batch_samples:
                    sig = hashlib.sha256(bytes(str(s.input_ids), "utf-8")).hexdigest()
                    if sig in seen_hashes:
                        dedup_dropped += 1
                        continue
                    seen_hashes.add(sig)
                    by_cat[cat].append(s)
            if done_n % 4 == 0 or done_n == len(jobs):
                print(
                    f"[temporal_synth] {done_n}/{len(jobs)} batches "
                    f"(accepted={sum(len(v) for v in by_cat.values())}, rej={rejected_total})",
                    flush=True,
                )

    total_llm = sum(len(v) for v in by_cat.values())
    rule_fallback_count = 0
    if total_llm < 20:
        tok = RwkvWorldTokenizer(vocab_path)
        asm = StreamAssembler(tok)
        for cat in ("temporal_causal", "env_input_boundary", "no_recall_honesty"):
            need = max(0, 8 - len(by_cat[cat]))
            if need > 0:
                for idx, spec in enumerate(generate_fallback_temporal_specs(cat, need, seed=1000 + idx * 0)):
                    segs = temporal_spec_to_segments(cat, spec, asm, seed=2000 + idx)
                    by_cat[cat].append(
                        build_training_sample(f"fb_{cat}_{idx}", CATEGORY_TO_TASK[cat], segs)
                    )
                    rule_fallback_count += 1

    temporal_samples = list(by_cat["temporal_causal"] + by_cat["env_input_boundary"] + by_cat["no_recall_honesty"])
    rng = random.Random(42)
    rng.shuffle(temporal_samples)
    export_samples_jsonl(temporal_samples, out_root / "temporal_only.jsonl")

    mixed_samples = list(temporal_samples)
    mix_added = 0
    if mix_with is not None and Path(mix_with).exists():
        base_samples = load_samples_jsonl(mix_with)
        mixed_samples.extend(base_samples)
        mix_added = len(base_samples)
    rng.shuffle(mixed_samples)
    export_samples_jsonl(mixed_samples, out_root / "mixed_s3_train.jsonl")

    manifest = {
        "base_url": base_url,
        "model": model,
        "stopped_early_reason": stopped_early_reason,
        "counts": {k: len(v) for k, v in by_cat.items()},
        "temporal_only_count": len(temporal_samples),
        "mixed_with_count": mix_added,
        "mixed_s3_count": len(mixed_samples),
        "rule_fallback_count": rule_fallback_count,
        "rejected_validation": rejected_total,
        "dedup_dropped": dedup_dropped,
        "batch_errors": errors[:10],
        "total_tokens_temporal": sum(len(s.input_ids) for s in temporal_samples),
        "active_loss_tokens_temporal": sum(sum(s.loss_mask) for s in temporal_samples),
        "total_tokens_mixed": sum(len(s.input_ids) for s in mixed_samples),
    }
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize temporal_v2 corpus via Magpie HTTPS API")
    parser.add_argument("--base-url", default="https://47.98.126.40/v1")
    parser.add_argument("--model", default="qoder-cn/qmodel_latest")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--insecure", action="store_true")
    parser.add_argument("--output-dir", default="datasets/temporal_v2")
    parser.add_argument("--mix-with", default="datasets/magpie_v1/s3_train.jsonl")
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--temporal-count", type=int, default=54)
    parser.add_argument("--boundary-count", type=int, default=54)
    parser.add_argument("--honesty-count", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = run_temporal_corpus_synthesis(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        verify_ssl=not args.insecure,
        output_dir=args.output_dir,
        mix_with=args.mix_with,
        vocab_path=args.vocab_path,
        temporal_count=args.temporal_count,
        boundary_count=args.boundary_count,
        honesty_count=args.honesty_count,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if manifest["temporal_only_count"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
