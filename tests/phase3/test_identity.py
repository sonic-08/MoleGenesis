"""Phase 3 tests for chemistry identity policy, stereochemistry, fragments, and tautomer views."""

from molgenesis.phase3.chemistry_identity import ChemistryIdentityPolicy, audit_identity_duplicates


def test_identity_canonical_stereo_and_fragments() -> None:
    pol = ChemistryIdentityPolicy(stereo_sensitive=True, allow_disconnected=False)
    r1 = pol.normalize("OCC")
    r2 = pol.normalize("CCO")
    assert r1.valid and r2.valid
    assert r1.canonical_isomeric_smiles == r2.canonical_isomeric_smiles == "CCO"

    # Stereo variants remain distinct under stereo_sensitive=True
    s1 = pol.normalize("C[C@H](O)Cl")
    s2 = pol.normalize("C[C@@H](O)Cl")
    assert s1.canonical_isomeric_smiles != s2.canonical_isomeric_smiles
    assert s1.connectivity_smiles == s2.connectivity_smiles

    # Multi-fragment / salt rejected cleanly
    salt = pol.normalize("CCO.[Na+].[Cl-]")
    assert not salt.valid
    assert salt.error == "multi_fragment_or_salt_rejected"

    # Invalid input fails cleanly
    bad = pol.normalize("INVALID_XYZ")
    assert not bad.valid

    dup = audit_identity_duplicates(["CCO", "OCC", "c1ccccc1"], pol)
    assert dup["unique_isomeric"] == 2
