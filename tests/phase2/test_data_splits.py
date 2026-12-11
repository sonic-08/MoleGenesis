"""Phase 2 tests for multi-boundary data and split leakage auditing."""

from pathlib import Path

import pandas as pd

from molgenesis.config import load_config
from molgenesis.phase2.audit import audit_data_and_splits


def test_audit_data_and_splits_detects_clean_and_leaked(tmp_path: Path) -> None:
    cfg = load_config("configs/phase2_smoke.yaml")
    cfg["data"]["tasks"] = ["esol"]
    splits_dir = tmp_path / "splits"
    proc_dir = tmp_path / "data" / "processed"
    splits_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    df = pd.DataFrame(
        {
            "molecule_id": ["m1", "m2", "m3", "m4"],
            "original_smiles": ["CCO", "c1ccccc1", "c1ccncc1", "C1CCCCC1"],
            "canonical_smiles": ["CCO", "c1ccccc1", "c1ccncc1", "C1CCCCC1"],
            "scaffold_id": ["ACYCLIC::CCO", "c1ccccc1", "c1ccncc1", "C1CCCCC1"],
            "task": ["esol"] * 4,
            "target": [-0.2, -2.0, -0.5, -3.0],
            "unit": ["log10(mol/L)"] * 4,
            "split": ["train", "val", "val", "test"],
            "val_role": ["none", "val_select", "val_cal", "none"],
            "source": ["esol"] * 4,
        }
    )
    df.to_csv(splits_dir / "esol.csv", index=False)
    df.to_csv(proc_dir / "esol.csv", index=False)
    pd.DataFrame({"canonical_smiles": ["CC(=O)O"], "scaffold_id": ["ACYCLIC::CC(=O)O"]}).to_csv(
        proc_dir / "generator.csv", index=False
    )

    res_clean = audit_data_and_splits(cfg, tmp_path, tmp_path / "out_clean")
    assert res_clean["split_manifest"]["any_leakage"] is False

    # Inject held-out SMILES into generator corpus -> must detect leakage
    pd.DataFrame({"canonical_smiles": ["C1CCCCC1"], "scaffold_id": ["C1CCCCC1"]}).to_csv(
        proc_dir / "generator.csv", index=False
    )
    res_leaked = audit_data_and_splits(cfg, tmp_path, tmp_path / "out_leaked")
    assert res_leaked["split_manifest"]["any_leakage"] is True
