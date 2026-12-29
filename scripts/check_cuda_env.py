"""Diagnostic CLI for local/cloud CUDA, Triton, and RWKV-7 environment verification."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from always_on.runtime.cuda_env import probe_cuda_env, run_cuda_smoke_test


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect CUDA and Always-On RWKV runtime environment")
    parser.add_argument("--smoke-gpu", action="store_true", help="Run CUDA bf16 + tiny RWKV-7 smoke test")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON report")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.smoke_gpu:
        payload = run_cuda_smoke_test()
        ok = bool(payload.get("passed", False))
    else:
        report = probe_cuda_env()
        payload = asdict(report)
        ok = True

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
