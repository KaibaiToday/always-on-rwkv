"""Synthesize an I1-I8 validated 65k-vocab Always-On RWKV corpus via Magpie LLM API."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import threading
from typing import Any, Sequence

from always_on.core.assembler import StreamAssembler
from always_on.core.rwkv_tokenizer import RwkvWorldTokenizer
from always_on.train.dataset import TrainingSample, build_training_sample, export_samples_jsonl
from always_on.train.llm_synth import (
    build_synthesis_prompt,
    call_openai_compat,
    parse_llm_json_array,
    spec_to_segments,
    validate_model_id,
)
from always_on.train.synth import TaskType

DOMAINS: tuple[str, ...] = (
    "软件工程与代码调试",
    "日程提醒与时间管理",
    "日常生活陪伴与闲聊",
    "读书笔记与知识梳理",
    "旅行规划与出行准备",
    "健康作息与运动习惯",
    "数据分析与报表整理",
    "服务器运维与故障排查",
    "产品灵感与需求讨论",
    "英语学习与双语表达",
    "做饭买菜与生活清单",
    "硬件折腾与物联网",
    "隐私安全与诚实拒答",
    "项目管理与周报跟进",
    "技术概念简明科普",
    "情绪倾听与温和回应",
)


def synthesize_batch_worker(
    *,
    base_url: str,
    model: str,
    fallback_model: str,
    task_type: TaskType,
    domain: str,
    count: int,
    seed_base: int,
    vocab_path: str | Path,
) -> tuple[list[TrainingSample], int, str]:
    """Call LLM once for `(task_type, domain)` and convert valid specs into TrainingSamples."""
    prompt = build_synthesis_prompt(task_type, domain, count)
    used_model = model
    try:
        raw = call_openai_compat(base_url, model, prompt)
    except Exception:
        used_model = fallback_model
        raw = call_openai_compat(base_url, fallback_model, prompt)

    specs = parse_llm_json_array(raw)
    tok = RwkvWorldTokenizer(vocab_path)
    asm = StreamAssembler(tok)
    samples: list[TrainingSample] = []
    rejected = 0

    for idx, spec in enumerate(specs):
        seed = seed_base + idx
        try:
            segs = spec_to_segments(task_type, spec, asm, seed=seed)
            samples.append(build_training_sample(f"llm_{task_type}_{seed}", task_type, segs))
        except Exception:
            rejected += 1
    return samples, rejected, used_model


def run_corpus_synthesis(
    *,
    base_url: str,
    model: str,
    fallback_model: str,
    output_dir: str | Path,
    vocab_path: str | Path,
    counts: dict[TaskType, int],
    batch_size: int = 6,
    workers: int = 4,
) -> dict[str, Any]:
    """Synthesize `counts` samples per task type in parallel and export S1/S2/S3 JSONLs."""
    validate_model_id(model)
    validate_model_id(fallback_model)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[TaskType, str, int, int]] = []
    seed_cursor = 0
    for task_type, target_n in counts.items():
        remaining = target_n
        domain_idx = 0
        while remaining > 0:
            ask_n = min(batch_size, remaining)
            domain = DOMAINS[(domain_idx + hash(task_type)) % len(DOMAINS)]
            jobs.append((task_type, domain, ask_n, seed_cursor))
            seed_cursor += ask_n + 10
            remaining -= ask_n
            domain_idx += 1

    by_type: dict[TaskType, list[TrainingSample]] = {"T1": [], "T2": [], "T3": [], "T4": [], "T5": []}
    seen_hashes: set[str] = set()
    lock = threading.Lock()
    rejected_total = 0
    dedup_dropped = 0
    errors: list[str] = []
    models_used: dict[str, int] = {}

    def _run_one(job: tuple[TaskType, str, int, int]) -> tuple[TaskType, list[TrainingSample], int, str]:
        t_type, dom, cnt, s_base = job
        return (
            t_type,
            *synthesize_batch_worker(
                base_url=base_url,
                model=model,
                fallback_model=fallback_model,
                task_type=t_type,
                domain=dom,
                count=cnt,
                seed_base=s_base,
                vocab_path=vocab_path,
            ),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one, job) for job in jobs]
        done_n = 0
        for fut in as_completed(futs):
            done_n += 1
            try:
                t_type, batch_samples, rej, used_m = fut.result()
            except Exception as exc:
                errors.append(str(exc))
                continue
            with lock:
                rejected_total += rej
                models_used[used_m] = models_used.get(used_m, 0) + 1
                for s in batch_samples:
                    sig = hashlib.sha256(bytes(str(s.input_ids), "utf-8")).hexdigest()
                    if sig in seen_hashes:
                        dedup_dropped += 1
                        continue
                    seen_hashes.add(sig)
                    by_type[t_type].append(s)
            if done_n % 5 == 0 or done_n == len(jobs):
                print(
                    f"[synth] {done_n}/{len(jobs)} batches done "
                    f"(accepted={sum(len(v) for v in by_type.values())}, rej={rejected_total})",
                    flush=True,
                )

    s1_samples = list(by_type["T1"])
    s2_samples = list(by_type["T2"] + by_type["T3"] + by_type["T5"])
    s3_samples = list(by_type["T1"] + by_type["T2"] + by_type["T3"] + by_type["T4"] + by_type["T5"])

    rng = random.Random(42)
    rng.shuffle(s2_samples)
    rng.shuffle(s3_samples)

    export_samples_jsonl(s1_samples, out_root / "s1_train.jsonl")
    export_samples_jsonl(s2_samples, out_root / "s2_train.jsonl")
    export_samples_jsonl(s3_samples, out_root / "s3_train.jsonl")

    manifest = {
        "base_url": base_url,
        "primary_model": model,
        "fallback_model": fallback_model,
        "models_used": models_used,
        "counts": {k: len(v) for k, v in by_type.items()},
        "splits": {
            "s1_train": len(s1_samples),
            "s2_train": len(s2_samples),
            "s3_train": len(s3_samples),
        },
        "rejected_validation": rejected_total,
        "dedup_dropped": dedup_dropped,
        "batch_errors": errors[:10],
        "total_tokens_s3": sum(len(s.input_ids) for s in s3_samples),
        "active_loss_tokens_s3": sum(sum(s.loss_mask) for s in s3_samples),
    }
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize Always-On RWKV corpus via Magpie LLM API")
    parser.add_argument("--base-url", default="http://127.0.0.1:3425/v1")
    parser.add_argument("--model", default="ali/qwen4-max")
    parser.add_argument("--fallback-model", default="qoder-cn/dfmodel")
    parser.add_argument("--output-dir", default="datasets/magpie_v1")
    parser.add_argument("--vocab-path", default="assets/tokenizer/rwkv_vocab_v20230424.json")
    parser.add_argument("--t1", type=int, default=120)
    parser.add_argument("--t2", type=int, default=60)
    parser.add_argument("--t3", type=int, default=60)
    parser.add_argument("--t4", type=int, default=48)
    parser.add_argument("--t5", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = run_corpus_synthesis(
        base_url=args.base_url,
        model=args.model,
        fallback_model=args.fallback_model,
        output_dir=args.output_dir,
        vocab_path=args.vocab_path,
        counts={"T1": args.t1, "T2": args.t2, "T3": args.t3, "T4": args.t4, "T5": args.t5},
        batch_size=args.batch_size,
        workers=args.workers,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if manifest["splits"]["s3_train"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
