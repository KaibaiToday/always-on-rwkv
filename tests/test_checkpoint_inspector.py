"""Unit tests for disk state checkpoint inspector and CLI inspect-state."""

from pathlib import Path

from always_on.cli import main
from always_on.core.state import StateManager, StateSnapshot, StateVersion
from always_on.runtime.checkpoint_inspector import inspect_checkpoint_dir


def test_checkpoint_inspector_and_cli_inspect_state(tmp_path: Path) -> None:
    ver = StateVersion(weight_sha="w1", adapter_sha="a1", tokenizer_sha="t1")
    mgr = StateManager(ver, disk_dir=tmp_path)
    mgr.save_checkpoint(
        "memo_1",
        StateSnapshot(
            payload={"x": [1, 2, 3]},
            step=120,
            weight_sha="w1",
            adapter_sha="a1",
            tokenizer_sha="t1",
            wall_clock=15.5,
            injected_obs_count=3,
        ),
        persist=True,
    )

    infos_match = inspect_checkpoint_dir(tmp_path, expected_version=ver)
    assert len(infos_match) == 1
    assert infos_match[0].name == "memo_1"
    assert infos_match[0].step == 120
    assert infos_match[0].compatible is True
    assert infos_match[0].state_bytes > 0

    infos_mismatch = inspect_checkpoint_dir(
        tmp_path, expected_version=StateVersion("w2", "a1", "t1")
    )
    assert infos_mismatch[0].compatible is False

    assert main(["inspect-state", "--dir", str(tmp_path)]) == 0
