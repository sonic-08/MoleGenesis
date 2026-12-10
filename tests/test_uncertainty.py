"""Unit tests for conformal calibration edge cases and applicability domain."""

import numpy as np

from molgenesis.uncertainty import ConformalCalibrator, compute_domain_similarities


def test_conformal_insufficient_samples_abstains() -> None:
    # For alpha=0.10, ceil((n+1)*0.9) <= n requires n >= 9
    cal = ConformalCalibrator.fit(
        y_cal=np.array([1.0, 2.0, 3.0]),
        pred_mean=np.array([1.1, 1.9, 3.2]),
        pred_std=None,
        alpha=0.10,
    )
    assert not cal.available
    assert cal.quantile is None
    lo, hi, hw = cal.predict_interval(np.array([1.5]))
    assert np.isnan(lo[0]) and np.isnan(hi[0]) and np.isnan(hw[0])


def test_conformal_finite_sample_coverage_and_normalization() -> None:
    rng = np.random.default_rng(7)
    y_cal = rng.normal(0.0, 1.0, size=50)
    mu_cal = np.zeros(50)
    std_cal = np.full(50, 0.5)
    cal = ConformalCalibrator.fit(y_cal, mu_cal, std_cal, alpha=0.10, normalize_by_spread=True, spread_floor=0.05)
    assert cal.available and cal.quantile is not None and cal.normalized

    lo, hi, hw = cal.predict_interval(np.array([0.0, 1.0]), np.array([0.5, 1.0]))
    assert hw[1] > hw[0]  # larger ensemble spread -> wider interval
    assert np.allclose(hi - lo, 2.0 * hw)


def test_domain_similarity_exact_match_is_one() -> None:
    sims = compute_domain_similarities(["CCO", "c1ccccc1"], ["CCO", "CC(=O)O"])
    assert np.isclose(sims[0], 1.0)
    assert sims[1] < 1.0
