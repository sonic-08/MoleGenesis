"""Phase 3 tests for ObjectivesV3 contract, directionality, and NaN rejection."""

import pytest

from molgenesis.phase3.objectives import ObjectivesV3
from molgenesis.phase3.provenance import load_yaml_dict


def test_objectives_v3_contract() -> None:
    obj_cfg = load_yaml_dict("configs/phase3/objectives_v3.yaml")
    pol_cfg = load_yaml_dict("configs/phase3/candidate_policy_v3.yaml")
    obj = ObjectivesV3(obj_cfg, pol_cfg)

    hi = obj.transform(-0.5, 0.4, 280.0, 0.5, "supported")
    lo = obj.transform(-3.5, 0.4, 280.0, 0.5, "supported")
    assert hi["objective_1"] < lo["objective_1"]
    assert hi["supported_only_feasible"] is True

    bord = obj.transform(-0.5, 0.4, 280.0, 0.25, "borderline")
    assert bord["feasible_all"] is True
    assert bord["supported_only_feasible"] is False

    with pytest.raises(ValueError):
        obj.transform(float("nan"), 0.2, 200.0, 0.4, "supported")
