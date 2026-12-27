"""Disk state checkpoint inspector and version-compatibility checker (§9.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from always_on.core.state import StateVersion


@dataclass(frozen=True)
class CheckpointInfo:
    """Metadata summary for a persisted checkpoint on disk."""

    name: str
    step: int
    wall_clock: float
    injected_obs_count: int
    weight_sha: str
    adapter_sha: str
    tokenizer_sha: str
    state_bytes: int
    compatible: bool | None = None


def inspect_checkpoint_dir(
    disk_dir: str | Path,
    *,
    expected_version: StateVersion | None = None,
) -> list[CheckpointInfo]:
    """Scan `disk_dir` for *.meta.json + *.state pairs and check version compatibility."""
    root = Path(disk_dir)
    if not root.exists():
        return []

    infos: list[CheckpointInfo] = []
    for meta_path in sorted(root.glob("*.meta.json")):
        name = meta_path.name[: -len(".meta.json")]
        state_path = root / f"{name}.state"
        if not state_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ver = StateVersion.from_dict(meta)
        compat = ver.matches(expected_version) if expected_version is not None else None
        infos.append(
            CheckpointInfo(
                name=name,
                step=int(meta.get("step", 0)),
                wall_clock=float(meta.get("wall_clock", 0.0)),
                injected_obs_count=int(meta.get("injected_obs_count", 0)),
                weight_sha=ver.weight_sha,
                adapter_sha=ver.adapter_sha,
                tokenizer_sha=ver.tokenizer_sha,
                state_bytes=state_path.stat().st_size,
                compatible=compat,
            )
        )
    return infos


def format_checkpoints_json(infos: list[CheckpointInfo]) -> str:
    return json.dumps([asdict(i) for i in infos], ensure_ascii=False, indent=2)
