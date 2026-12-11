"""Phase 2 tests for ObjectiveContract directionality, units, and no OOD offset contamination."""

import pytest

from molgenesis.phase2.objective_contract import ObjectiveContract


def test_objective_direction_and_feasibility() -> None:
    contract = ObjectiveContract()
    high_sol = contract.transform(pred_logS=-1.0, uncertainty_half_width=0.4, mol_weight=280.0, max_train_tanimoto=0.5, domain_status="supported")
    low_sol = contract.transform(pred_logS=-4.0, uncertainty_half_width=0.4, mol_weight=280.0, max_train_tanimoto=0.5, domain_status="supported")
    assert high_sol["f1_solubility"] < low_sol["f1_solubility"]
    assert high_sol["feasible"] is True

    # Unsupported candidate must NOT have +10.0 added to f1_solubility, and must be infeasible
    ood = contract.transform(pred_logS=-1.0, uncertainty_half_width=0.4, mol_weight=280.0, max_train_tanimoto=0.1, domain_status="unsupported")
    assert ood["f1_solubility"] == pytest.approx(high_sol["f1_solubility"])
    assert ood["feasible"] is False


def test_objective_rejects_nan() -> None:
    contract = ObjectiveContract()
    with pytest.raises(ValueError):
        contract.transform(float("nan"), 0.2, 200.0, 0.4, "supported")
