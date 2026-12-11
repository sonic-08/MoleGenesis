"""Phase 3 tests for split-conformal quantiles, risk-coverage curves, and risk policies."""

import numpy as np

from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.phase3.risk_policy import RiskPolicyV3
from molgenesis.phase3.uncertainty import compute_risk_coverage_curve, evaluate_uncertainty_study


def test_uncertainty_study_and_risk_policy() -> None:
    rng = np.random.default_rng(11)
    y_cal = rng.normal(0.0, 1.0, size=25)
    mu_cal = np.zeros(25)
    std_cal = np.full(25, 0.5)
    y_te = rng.normal(0.0, 1.0, size=20)
    mu_te = np.zeros(20)
    std_te = np.linspace(0.1, 1.0, 20)
    statuses = ["supported"] * 12 + ["borderline"] * 5 + ["unsupported"] * 3

    study = evaluate_uncertainty_study(y_cal, mu_cal, std_cal, y_te, mu_te, std_te, statuses, alphas=(0.10,))
    assert len(study["group_rows"]) == 8  # 2 methods * 4 groups
    rc = compute_risk_coverage_curve(y_te, mu_te, std_te)
    assert len(rc) == 6 and rc[0]["retained_fraction"] == 1.0

    pol = RiskPolicyV3.from_configs(load_yaml_dict("configs/phase3/candidate_policy_v3.yaml"), load_yaml_dict("configs/phase3/objectives_v3.yaml"))
    assert pol.evaluate_candidate("borderline", 0.5, "constrained_supported")[0] is False
    assert pol.evaluate_candidate("supported", 3.0, "risk_budget")[0] is False
    assert pol.evaluate_candidate("supported", 1.0, "risk_budget")[0] is True
