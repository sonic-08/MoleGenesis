"""Unit tests for deterministic scaffold splitting and leakage auditing."""

import pandas as pd

from molgenesis.chemistry import check_molecule
from molgenesis.splits import audit_splits, scaffold_split

CHEM_CFG = {
    "domain_version": "1.0.0",
    "allowed_elements": ["C", "H", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B"],
    "max_heavy_atoms": 50,
    "min_heavy_atoms": 3,
    "max_molecular_weight": 700.0,
    "allow_disconnected": False,
    "allow_radicals": False,
    "allow_isotopes": False,
    "preserve_stereochemistry": True,
}


def _make_toy_df() -> pd.DataFrame:
    smiles = [
        "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "Nc1ccccc1",
        "c1ccncc1", "Cc1ccncc1", "Oc1ccncc1",
        "C1CCCCC1", "CC1CCCCC1", "OC1CCCCC1",
        "CCO", "CCCO", "CCCCO", "CCCCCO",
        "CC(=O)O", "CCC(=O)O", "CCCC(=O)O",
        "c1ccc2ccccc2c1", "Cc1ccc2ccccc2c1", "Oc1ccc2ccccc2c1",
    ]
    rows = []
    for i, s in enumerate(smiles):
        chk = check_molecule(s, CHEM_CFG)
        assert chk.accepted
        rows.append(
            {
                "molecule_id": f"m{i}",
                "original_smiles": s,
                "canonical_smiles": chk.canonical_smiles,
                "scaffold_id": chk.scaffold_id,
                "task": "esol",
                "target": float(-i * 0.2),
                "unit": "log10(mol/L)",
                "source": "toy",
            }
        )
    return pd.DataFrame(rows)


def test_scaffold_split_deterministic_and_no_leakage() -> None:
    df = _make_toy_df()
    s1 = scaffold_split(df, (0.70, 0.15, 0.15), seed=42, min_calibration_samples=3)
    s2 = scaffold_split(df, (0.70, 0.15, 0.15), seed=42, min_calibration_samples=3)
    assert s1["split"].tolist() == s2["split"].tolist()

    audit = audit_splits(s1)
    assert not audit["leakage_detected"]
    assert all(c > 0 for c in audit["counts"].values())
