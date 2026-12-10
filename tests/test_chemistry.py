"""Unit tests for chemistry parsing, domain filtering, descriptors, and scaffolds."""

from rdkit import Chem

from molgenesis.chemistry import (
    check_molecule,
    compute_descriptors,
    compute_morgan_fingerprint,
    compute_scaffold_id,
)

BASE_CHEM_CFG = {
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


def test_invalid_and_empty_smiles() -> None:
    assert not check_molecule("", BASE_CHEM_CFG).valid
    assert not check_molecule(None, BASE_CHEM_CFG).valid
    assert not check_molecule("not_a_smiles_123", BASE_CHEM_CFG).valid


def test_domain_rejections() -> None:
    # Disconnected salt
    res_salt = check_molecule("CCO.[Na+].[Cl-]", BASE_CHEM_CFG)
    assert res_salt.valid and not res_salt.accepted
    assert res_salt.reason == "disconnected_or_salt"

    # Unsupported element
    res_si = check_molecule("C[Si](C)(C)C", BASE_CHEM_CFG)
    assert res_si.valid and not res_si.accepted
    assert "unsupported_element" in (res_si.reason or "")

    # Radical
    res_rad = check_molecule("[CH3]", BASE_CHEM_CFG)
    assert res_rad.valid and not res_rad.accepted
    assert res_rad.reason == "radical_not_allowed"

    # Excluded hazard group (acyl chloride)
    res_haz = check_molecule("CC(=O)Cl", BASE_CHEM_CFG)
    assert res_haz.valid and not res_haz.accepted
    assert "excluded_functional_group" in (res_haz.reason or "")


def test_valid_canonicalization_descriptors_and_scaffolds() -> None:
    res = check_molecule("c1ccccc1O", BASE_CHEM_CFG)
    assert res.valid and res.accepted
    assert res.canonical_smiles == "Oc1ccccc1"
    assert res.scaffold_id == "c1ccccc1"

    # Acyclic molecule gets explicit ACYCLIC prefix
    acyc = check_molecule("CCO", BASE_CHEM_CFG)
    assert acyc.accepted
    assert acyc.scaffold_id == "ACYCLIC::CCO"

    mol = Chem.MolFromSmiles("Oc1ccccc1")
    assert mol is not None
    desc = compute_descriptors(mol)
    assert desc["heavy_atoms"] == 7.0
    assert desc["ring_count"] == 1.0

    fp = compute_morgan_fingerprint(mol, radius=2, nbits=256)
    assert fp.shape == (256,)
    assert fp.sum() > 0
