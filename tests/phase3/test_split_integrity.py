"""Phase 3 tests for multi-boundary split integrity and leakage failure detection."""

from pathlib import Path

import pandas as pd

from molgenesis.phase3.split_audit import verify_split_boundaries


def test_split_integrity_catches_scaffold_leakage(tmp_path: Path) -> None:
    sdir = tmp_path / "splits"
    sdir.mkdir()
    df = pd.DataFrame(
        {
            "canonical_smiles": ["c1ccccc1", "Cc1ccccc1", "c1ccncc1", "C1CCCCC1"],
            "scaffold_id": ["c1ccccc1", "c1ccccc1", "c1ccncc1", "C1CCCCC1"],
            "split": ["train", "test", "val", "val"],
            "val_role": ["none", "none", "val_select", "val_cal"],
        }
    )
    df.to_csv(sdir / "esol.csv", index=False)
    res = verify_split_boundaries(sdir, ["esol"])
    assert res["any_forbidden_overlap"] is True
    assert res["tasks"]["esol"]["leakage_detected"] is True
