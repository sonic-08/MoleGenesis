"""Phase 3-D: Split-conformal evaluation, risk-coverage abstention curves, and calibration audits."""

from __future__ import annotations

from typing import Any

import numpy as np

from molgenesis.phase2.calibration import wilson_ci
from molgenesis.uncertainty import ConformalCalibrator


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty_score: np.ndarray,
    fractions: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
) -> list[dict[str, Any]]:
    """Compute test MAE vs retained population fraction when abstaining on highest uncertainty."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    unc = np.asarray(uncertainty_score, dtype=np.float64)
    n = len(yt)
    if n == 0:
        return []

    order = np.argsort(unc)  # ascending uncertainty -> keep lowest uncertainty first
    abs_err = np.abs(yt - yp)
    curve = []
    for frac in fractions:
        k = max(1, int(round(frac * n)))
        sel = order[:k]
        curve.append(
            {
                "retained_fraction": float(k / n),
                "abstention_rate": float(1.0 - k / n),
                "retained_count": k,
                "mae": float(np.mean(abs_err[sel])),
                "rmse": float(np.sqrt(np.mean(abs_err[sel] ** 2))),
                "max_uncertainty_retained": float(np.max(unc[sel])),
            }
        )
    return curve


def evaluate_uncertainty_study(
    y_cal: np.ndarray,
    mu_cal: np.ndarray,
    std_cal: np.ndarray,
    y_test: np.ndarray,
    mu_test: np.ndarray,
    std_test: np.ndarray,
    domain_statuses_test: list[str],
    alphas: tuple[float, ...] = (0.20, 0.10, 0.05),
    spread_floor: float = 0.05,
) -> dict[str, Any]:
    """Compare absolute-residual vs normalized split-conformal and compute group/risk diagnostics."""
    group_rows: list[dict[str, Any]] = []
    st_arr = np.asarray(domain_statuses_test, dtype=object)

    for method, norm in [("split_conformal_abs", False), ("split_conformal_norm", True)]:
        if norm and not np.any(std_cal > 1e-12):
            continue
        for alpha in alphas:
            cal = ConformalCalibrator.fit(y_cal, mu_cal, std_cal, alpha=float(alpha), normalize_by_spread=norm, spread_floor=spread_floor)
            lo, hi, hw = cal.predict_interval(mu_test, std_test)
            covered = (y_test >= lo) & (y_test <= hi) if cal.available else np.zeros(len(y_test), dtype=bool)
            abs_err = np.abs(y_test - mu_test)

            # Global & per-group rows
            for grp_name, mask in [
                ("all", np.ones(len(y_test), dtype=bool)),
                ("supported", st_arr == "supported"),
                ("borderline", st_arr == "borderline"),
                ("unsupported", st_arr == "unsupported"),
            ]:
                cnt = int(np.sum(mask))
                n_cov = int(np.sum(covered[mask])) if (cal.available and cnt > 0) else 0
                ci_lo, ci_hi = wilson_ci(n_cov, cnt) if (cal.available and cnt > 0) else (None, None)
                group_rows.append(
                    {
                        "method": method,
                        "alpha": float(alpha),
                        "nominal_coverage": 1.0 - float(alpha),
                        "group": grp_name,
                        "n": cnt,
                        "available": cal.available,
                        "observed_coverage": float(n_cov / cnt) if (cal.available and cnt > 0) else None,
                        "coverage_ci95_lo": ci_lo,
                        "coverage_ci95_hi": ci_hi,
                        "mean_width": float(np.mean(2.0 * hw[mask])) if (cal.available and cnt > 0) else None,
                        "mae": float(np.mean(abs_err[mask])) if cnt > 0 else None,
                    }
                )

    risk_curve_std = compute_risk_coverage_curve(y_test, mu_test, std_test)
    return {
        "group_rows": group_rows,
        "risk_coverage_by_std": risk_curve_std,
        "selection_shift_notice": "Coverage on optimized generated molecules has NOT been established under exchangeability.",
    }
