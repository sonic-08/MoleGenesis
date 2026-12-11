"""Phase 2 tests for multi-alpha calibration suite, Wilson CI, and abstention."""

import numpy as np

from molgenesis.phase2.calibration import evaluate_calibration_suite


def test_calibration_suite_multi_alpha_and_abstention() -> None:
    rng = np.random.default_rng(42)
    y_cal = rng.normal(0.0, 1.0, size=30)
    mu_cal = np.zeros(30)
    std_cal = np.full(30, 0.5)
    y_te = rng.normal(0.0, 1.0, size=20)
    mu_te = np.zeros(20)
    std_te = np.full(20, 0.5)
    statuses = ["supported"] * 15 + ["unsupported"] * 5

    suite = evaluate_calibration_suite(
        y_cal, mu_cal, std_cal, y_te, mu_te, std_te, statuses, alphas=[0.20, 0.10, 0.05]
    )
    entries = suite["comparisons"]
    assert len(entries) == 6  # 2 methods * 3 alphas
    # For n_cal=30, alpha=0.05 requires k=ceil(31*0.95)=30 <= 30 (available=True)
    # Test small n_cal=5 -> must abstain cleanly
    small = evaluate_calibration_suite(
        y_cal[:5], mu_cal[:5], std_cal[:5], y_te, mu_te, std_te, statuses, alphas=[0.10]
    )
    assert all(not c["available"] for c in small["comparisons"])
