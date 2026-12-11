"""Phase 2 tests for legacy export audit and schema validation."""

from pathlib import Path

import pytest

from molgenesis.phase2.audit import audit_legacy_exports


def test_audit_legacy_exports_real_archive(tmp_path: Path) -> None:
    res = audit_legacy_exports("experiments/legacy/run_20261211_033004", tmp_path / "audit")
    assert res["run_id"] == "run_20261211_033004"
    assert res["summary_audit"]["provenance"] == "recomputed_from_exports"
    assert res["reported_only"]["provenance"] == "reported_only"
    assert res["candidates_audit"]["objective_formula_audit"]["formula_confirmed"] is True
    assert res["candidates_audit"]["pi_ordering_valid"] is True
    assert (tmp_path / "audit" / "legacy_comparison.csv").exists()
    assert (tmp_path / "audit" / "phase2_baseline_metrics.json").exists()


def test_audit_fails_on_missing_legacy_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        audit_legacy_exports(tmp_path / "missing", tmp_path / "out")
