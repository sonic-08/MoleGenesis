"""Phase 2 tests for 3-state applicability domain policy."""

from molgenesis.phase2.domain import ApplicabilityDomainPolicy


def test_three_state_domain_policy() -> None:
    policy = ApplicabilityDomainPolicy(
        train_smiles=["c1ccccc1", "Oc1ccccc1", "CCO"],
        supported_similarity=0.30,
        borderline_similarity=0.15,
        mw_range=(40.0, 500.0),
    )
    assert policy.assess_smiles("c1ccccc1").status == "supported"
    assert policy.assess_smiles("Cc1ccccc1").status in ("supported", "borderline")
    assert policy.assess_smiles("CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC").status == "unsupported"
