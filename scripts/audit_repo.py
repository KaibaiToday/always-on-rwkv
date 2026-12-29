"""Automated repository audit: py_compile, module imports, AST core-isolation, configs, worklog."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import importlib
import json
from pathlib import Path
import py_compile
from typing import Sequence

from always_on.config import load_config
from always_on.train.cloud_runner import load_train_config

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AuditReport:
    """Result of automated repository health and invariant audit."""

    compiled_files: int
    imported_modules: int
    configs_validated: int
    index_lines: int
    errors: tuple[str, ...]
    passed: bool


def run_audit(root: Path = ROOT) -> AuditReport:
    errors: list[str] = []
    compiled = 0
    for folder in ("always_on", "scripts", "tests"):
        base = root / folder
        if not base.exists():
            continue
        for py_file in base.rglob("*.py"):
            try:
                py_compile.compile(str(py_file), doraise=True)
                compiled += 1
            except py_compile.PyCompileError as exc:
                errors.append(f"py_compile failed for {py_file}: {exc}")

    # Import every module under always_on/
    imported = 0
    pkg_root = root / "always_on"
    for py_file in pkg_root.rglob("*.py"):
        rel = py_file.relative_to(root).with_suffix("")
        mod_name = ".".join(rel.parts)
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[: -len(".__init__")]
        try:
            importlib.import_module(mod_name)
            imported += 1
        except Exception as exc:
            errors.append(f"import failed for {mod_name}: {exc}")

    # AST isolation check for always_on/core/
    forbidden = ("always_on.runtime", "torch", "transformers", "httpx", "fastapi")
    for py_file in (pkg_root / "core").glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(forbidden):
                        errors.append(f"core isolation violation in {py_file.name}: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(forbidden):
                errors.append(f"core isolation violation in {py_file.name}: {node.module}")

    # Config validation
    configs_ok = 0
    for cfg_name in ("local_dev.yaml", "local_cuda.yaml", "cloud_gpu.yaml"):
        try:
            load_config(root / "configs" / cfg_name)
            configs_ok += 1
        except Exception as exc:
            errors.append(f"config validation failed for {cfg_name}: {exc}")
    for train_cfg_name in ("train_lora_a100.yaml", "train_lora_4060.yaml"):
        try:
            load_train_config(root / "configs" / train_cfg_name)
            configs_ok += 1
        except Exception as exc:
            errors.append(f"train config validation failed for {train_cfg_name}: {exc}")

    # worklog/INDEX.md line budget (<= 30 lines per AGENTS.md)
    index_path = root / "worklog" / "INDEX.md"
    index_lines = len(index_path.read_text(encoding="utf-8").splitlines()) if index_path.exists() else 0
    if index_lines == 0 or index_lines > 30:
        errors.append(f"worklog/INDEX.md line count {index_lines} violates (1..30) budget")

    return AuditReport(
        compiled_files=compiled,
        imported_modules=imported,
        configs_validated=configs_ok,
        index_lines=index_lines,
        errors=tuple(errors),
        passed=len(errors) == 0,
    )


def main(argv: Sequence[str] | None = None) -> int:
    _ = argv
    rep = run_audit()
    print(json.dumps(asdict(rep), ensure_ascii=False, indent=2))
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
