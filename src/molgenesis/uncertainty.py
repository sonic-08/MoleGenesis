"""Uncertainty quantification: split-conformal calibration and applicability domain checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem

from molgenesis.chemistry import compute_morgan_fingerprint, max_tanimoto_similarity


@dataclass
class ConformalCalibrator:
    """Split-conformal regression interval calibrator."""

    alpha: float
    quantile: float | None
    available: bool
    reason: str | None
    normalized: bool
    spread_floor: float
    n_cal: int

    @classmethod
    def fit(
        cls,
        y_cal: np.ndarray,
        pred_mean: np.ndarray,
        pred_std: np.ndarray | None,
        alpha: float = 0.10,
        normalize_by_spread: bool = True,
        spread_floor: float = 0.05,
    ) -> "ConformalCalibrator":
        y_arr = np.asarray(y_cal, dtype=np.float64)
        mu_arr = np.asarray(pred_mean, dtype=np.float64)
        n = int(len(y_arr))
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")

        k = math.ceil((n + 1) * (1.0 - alpha))
        if n == 0 or k > n:
            return cls(
                alpha=alpha,
                quantile=None,
                available=False,
                reason=f"insufficient_calibration_samples: n={n}, required k={k} <= n for alpha={alpha}",
                normalized=False,
                spread_floor=spread_floor,
                n_cal=n,
            )

        use_norm = bool(
            normalize_by_spread
            and pred_std is not None
            and np.any(np.asarray(pred_std) > 1e-12)
        )
        abs_res = np.abs(y_arr - mu_arr)
        if use_norm:
            scale = np.maximum(np.asarray(pred_std, dtype=np.float64), spread_floor)
            scores = abs_res / scale
        else:
            scores = abs_res

        sorted_scores = np.sort(scores)
        q = float(sorted_scores[k - 1])
        return cls(
            alpha=alpha,
            quantile=q,
            available=True,
            reason=None,
            normalized=use_norm,
            spread_floor=spread_floor,
            n_cal=n,
        )

    def predict_interval(
        self,
        pred_mean: np.ndarray,
        pred_std: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (lower, upper, half_width). If unavailable, returns NaN arrays."""
        mu = np.asarray(pred_mean, dtype=np.float64)
        if not self.available or self.quantile is None:
            nans = np.full_like(mu, np.nan, dtype=np.float64)
            return nans, nans, nans

        if self.normalized and pred_std is not None:
            scale = np.maximum(np.asarray(pred_std, dtype=np.float64), self.spread_floor)
        else:
            scale = np.ones_like(mu, dtype=np.float64)

        half_width = self.quantile * scale
        return mu - half_width, mu + half_width, half_width

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "nominal_coverage": 1.0 - self.alpha,
            "quantile": self.quantile,
            "available": self.available,
            "reason": self.reason,
            "normalized": self.normalized,
            "spread_floor": self.spread_floor,
            "n_cal": self.n_cal,
            "caveat": (
                "Conformal coverage is marginal under exchangeability and is NOT guaranteed "
                "under scaffold shift or optimization-induced selection. Intervals are not safety probabilities."
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConformalCalibrator":
        return cls(
            alpha=float(data["alpha"]),
            quantile=float(data["quantile"]) if data.get("quantile") is not None else None,
            available=bool(data["available"]),
            reason=data.get("reason"),
            normalized=bool(data.get("normalized", False)),
            spread_floor=float(data.get("spread_floor", 0.05)),
            n_cal=int(data.get("n_cal", 0)),
        )


def compute_domain_similarities(
    query_smiles: list[str],
    train_smiles: list[str],
    radius: int = 2,
    nbits: int = 1024,
) -> np.ndarray:
    """Compute max Tanimoto similarity of each query SMILES to the training set."""
    train_fps = []
    for smi in train_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            train_fps.append(compute_morgan_fingerprint(mol, radius=radius, nbits=nbits))
    ref_mat = np.stack(train_fps, axis=0) if train_fps else np.zeros((0, nbits), dtype=np.float32)

    sims = np.zeros((len(query_smiles),), dtype=np.float64)
    for i, smi in enumerate(query_smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            sims[i] = 0.0
        else:
            q_fp = compute_morgan_fingerprint(mol, radius=radius, nbits=nbits)
            sims[i] = max_tanimoto_similarity(q_fp, ref_mat)
    return sims


def evaluate_calibration(
    y_true: np.ndarray,
    pred_mean: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    half_width: np.ndarray,
    in_domain: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Evaluate empirical coverage, interval width, and domain-stratified error."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    mu_arr = np.asarray(pred_mean, dtype=np.float64)
    abs_err = np.abs(y_arr - mu_arr)

    valid_intervals = np.isfinite(lower) & np.isfinite(upper)
    if np.any(valid_intervals):
        covered = (y_arr >= lower) & (y_arr <= upper)
        obs_cov = float(np.mean(covered[valid_intervals]))
        mean_width = float(np.mean(2.0 * half_width[valid_intervals]))
        median_width = float(np.median(2.0 * half_width[valid_intervals]))
        if np.std(half_width[valid_intervals]) > 1e-12 and np.std(abs_err[valid_intervals]) > 1e-12:
            corr = float(np.corrcoef(abs_err[valid_intervals], half_width[valid_intervals])[0, 1])
        else:
            corr = None
    else:
        obs_cov = None
        mean_width = None
        median_width = None
        corr = None

    stratified: dict[str, Any] = {}
    for label, mask in [("in_domain", in_domain), ("out_of_domain", ~in_domain)]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            stratified[label] = {"count": 0, "mae": None, "rmse": None, "coverage": None}
        else:
            err_sub = abs_err[mask]
            cov_sub = (
                float(np.mean(((y_arr >= lower) & (y_arr <= upper))[mask & valid_intervals]))
                if np.any(mask & valid_intervals)
                else None
            )
            stratified[label] = {
                "count": cnt,
                "mae": float(np.mean(err_sub)),
                "rmse": float(np.sqrt(np.mean(err_sub ** 2))),
                "coverage": cov_sub,
            }

    return {
        "n": int(len(y_arr)),
        "nominal_coverage": 1.0 - alpha,
        "observed_coverage": obs_cov,
        "mean_interval_width": mean_width,
        "median_interval_width": median_width,
        "error_width_pearson": corr,
        "domain_stratified": stratified,
    }
