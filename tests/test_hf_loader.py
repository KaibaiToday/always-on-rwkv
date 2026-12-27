"""Unit tests for safe HF loader checks, SHA version binding, and worker NLL parity."""

from pathlib import Path
import pytest

from always_on.runtime.hf_loader import (
    build_state_version_from_files,
    check_hf_repo,
    load_hf_worker,
    run_worker_nll_parity,
)
from always_on.runtime.worker import MockWorker


def test_check_hf_repo_and_fail_fast_when_incomplete(tmp_path: Path) -> None:
    hf_dir = tmp_path / "rwkv7"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text("{}", encoding="utf-8")

    st = check_hf_repo(hf_dir)
    assert st.ready is False
    assert set(st.missing_files) == {"modeling_rwkv7.py", "tokenizer.json"}

    with pytest.raises(FileNotFoundError, match="missing required files"):
        load_hf_worker(hf_dir=hf_dir, weights_path=tmp_path / "model.safetensors")


def test_state_version_sha_and_worker_nll_parity(tmp_path: Path) -> None:
    w = tmp_path / "model.safetensors"
    t = tmp_path / "tokenizer.json"
    w.write_bytes(b"weights-v1")
    t.write_bytes(b"tok-v1")

    ver1 = build_state_version_from_files(weights_path=w, tokenizer_path=t)
    ver2 = build_state_version_from_files(weights_path=w, tokenizer_path=t)
    assert ver1.matches(ver2)
    assert len(ver1.weight_sha) == 16

    worker = MockWorker(default_nll=1.5, nll_overrides={42: 4.0})
    rep = run_worker_nll_parity(worker, [10, 42, 11], tol=1e-4)
    assert rep.passed is True
    assert rep.max_nll_diff == 0.0
    assert rep.token_count == 3
