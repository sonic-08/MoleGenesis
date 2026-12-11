"""Phase 5: Multi-alpha conformal calibration comparison, Wilson CIs, and abstention."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from molgenesis.uncertainty import ConformalCalibrator


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """Compute Wilson score 95% confidence interval for empirical coverage."""
    if total <= 0:
        return None, None
    p = successes / total
    denom = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_calibration_suite(
    y_cal: np.ndarray,
    mu_cal: np.ndarray,
    std_cal: np.ndarray | None,
    y_test: np.ndarray,
    mu_test: np.ndarray,
    std_test: np.ndarray | None,
    domain_statuses_test: list[str],
    alphas: list[float] = (0.20, 0.10, 0.05),
    spread_floor: float = 0.05,
) -> dict[str, Any]:
    """Compare constant-width vs scaled split-conformal intervals across alpha levels and domain states."""
    results: list[dict[str, Any]] = []
    status_arr = np.asarray(domain_statuses_test, dtype=object)

    for method_name, norm_flag in [("constant", False), ("scaled_std", True)]:
        if norm_flag and (std_cal is None or not np.any(std_cal > 1e-12)):
            continue
        for alpha in alphas:
            cal = ConformalCalibrator.fit(
                y_cal=y_cal,
                pred_mean=mu_cal,
                pred_std=std_cal,
                alpha=float(alpha),
                normalize_by_spread=norm_flag,
                spread_floor=spread_floor,
            )
            lo, hi, hw = cal.predict_interval(mu_test, std_test)
            abs_err = np.abs(y_test - mu_test)

            if cal.available:
                covered = (y_test >= lo) & (y_test <= hi)
                n_cov = int(np.sum(covered))
                obs_cov = float(n_cov / len(y_test)) if len(y_test) > 0 else None
                ci_lo, ci_hi = wilson_ci(n_cov, len(y_test))
                mean_w = float(np.mean(2.0 * hw))
                median_w = float(np.median(2.0 * hw))
                corr = (
                    float(np.corrcoef(abs_err, hw)[0, 1])
                    if len(y_test) >= 3 and np.std(hw) > 1e-12 and np.std(abs_err) > 1e-12
                    else None
                )
            else:
                obs_cov, ci_lo, ci_hi, mean_w, median_w, corr = None, None, None, None, None, None
                covered = np.zeros(len(y_test), dtype=bool)

            strat_domain: dict[str, Any] = {}
            for st in ("supported", "borderline", "unsupported"):
                mask = status_arr == st
                cnt = int(np.sum(mask))
                if cnt == 0:
                    strat_domain[st] = {"count": 0, "mae": None, "coverage": None, "abstain_recommended": st == "unsupported"}
                else:
                    strat_domain[st] = {
                        "count": cnt,
                        "mae": float(np.mean(abs_err[mask])),
                        "coverage": float(np.mean(covered[mask])) if cal.available else None,
                        "mean_width": float(np.mean(2.0 * hw[mask])) if cal.available else None,
                        "abstain_recommended": st == "unsupported",
                    }

            results.append(
                {
                    "method": method_name,
                    "alpha": float(alpha),
                    "nominal_coverage": 1.0 - float(alpha),
                    "available": cal.available,
                    "reason": cal.reason,
                    "n_cal": cal.n_cal,
                    "n_test": int(len(y_test)),
                    "observed_coverage": obs_cov,
                    "coverage_wilson_ci95": [ci_lo, ci_hi],
                    "mean_interval_width": mean_w,
                    "median_interval_width": median_w,
                    "error_width_pearson": corr,
                    "domain_stratified": strat_domain,
                    "calibrator_state": cal.to_dict(),
                }
            )

    return {"comparisons": results}
