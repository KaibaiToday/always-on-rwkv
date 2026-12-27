"""Verify HF RWKV-7 1.5B checkpoint files and compute SHA-256 hashes (§2.1)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

REQUIRED_HF_FILES: tuple[str, ...] = (
    "config.json",
    "modeling_rwkv7.py",
    "tokenizer.json",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_checkpoint(
    *,
    hf_dir: str | Path,
    weights_path: str | Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    hf_root = Path(hf_dir)
    w_path = Path(weights_path)
    present = [name for name in REQUIRED_HF_FILES if (hf_root / name).exists()]
    missing = [name for name in REQUIRED_HF_FILES if name not in present]

    weights_exists = w_path.exists()
    weights_sha = sha256_file(w_path) if (weights_exists and not dry_run) else None
    return {
        "hf_dir": str(hf_root),
        "weights_path": str(w_path),
        "weights_exists": weights_exists,
        "weights_sha256": weights_sha,
        "present_hf_files": present,
        "missing_hf_files": missing,
        "ready": weights_exists and len(missing) == 0,
        "dry_run": dry_run,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify HF RWKV7-1.5B checkpoint completeness")
    parser.add_argument("--hf-dir", default="hf_cache/RWKV7-1.5B")
    parser.add_argument("--weights", default="assets/models/model.safetensors")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = inspect_checkpoint(hf_dir=args.hf_dir, weights_path=args.weights, dry_run=args.dry_run)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0 if (args.dry_run or report["ready"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
