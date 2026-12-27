"""Configuration loader for Always-On RWKV runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and validate required top-level sections."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")

    required_sections = ("worker", "sampling", "rhythm", "output", "surprise", "recall", "state")
    missing = [sec for sec in required_sections if sec not in data]
    if missing:
        raise ValueError(f"Missing required config sections: {', '.join(missing)}")

    return data
