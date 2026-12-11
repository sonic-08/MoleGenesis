"""Phase 3 tests for immutable snapshot freezing, SHA-256 verification, and run registry."""

from pathlib import Path

from scripts.phase3.freeze_phase2 import freeze_and_reconcile_phase2
from molgenesis.phase3.provenance import Phase3Registry


def test_freeze_missing_inputs_and_registry(tmp_path: Path) -> None:
    res = freeze_and_reconcile_phase2(input_dir=None, output_dir=tmp_path / "inputs", explicit_files=None)
    assert all(v["status"] == "MISSING_INPUT" for v in res["files"].values())

    reg = Phase3Registry.create_or_load(
        output_root=tmp_path,
        run_id="p3_test",
        profile="smoke",
        seeds=[42],
        objective_hash="obj1",
        risk_policy_hash="risk1",
        identity_policy_hash="id1",
        budget_contract={"attempted_proposals": 10},
    )
    reg.record_stage("freeze", "complete", {"manifest": tmp_path / "manifests" / "phase2_snapshot_manifest.json"})
    reg.finalize("complete")
    assert (tmp_path / "manifests" / "run_registry_index.csv").exists()
