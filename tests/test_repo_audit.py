"""Tests for scripts/audit_repo.py."""

from scripts.audit_repo import main, run_audit


def test_repo_audit_passes_cleanly() -> None:
    rep = run_audit()
    assert rep.passed is True, f"Audit errors: {rep.errors}"
    assert rep.compiled_files >= 40
    assert rep.imported_modules >= 25
    assert rep.configs_validated == 3
    assert rep.index_lines <= 30
    assert main([]) == 0
