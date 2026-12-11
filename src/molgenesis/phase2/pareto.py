"""Phase 6: Pareto dominance and feasible-only hypervolume computation."""

from __future__ import annotations

import numpy as np
from pymoo.indicators.hv import HV


def pareto_front_indices(
    objectives: np.ndarray,
    feasible_mask: np.ndarray | None = None,
) -> list[int]:
    """Return sorted indices of non-dominated feasible rows under strict minimization."""
    if len(objectives) == 0:
        return []
    if not np.isfinite(objectives).all():
        raise ValueError("Objectives contain NaN or Inf.")

    if feasible_mask is None:
        cand_indices = list(range(len(objectives)))
    else:
        cand_indices = [int(i) for i in range(len(objectives)) if bool(feasible_mask[i])]

    if not cand_indices:
        return []

    sub = objectives[cand_indices]
    n = sub.shape[0]
    is_dom = np.zeros(n, dtype=bool)
    for i in range(n):
        if is_dom[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if np.all(sub[j] <= sub[i]) and np.any(sub[j] < sub[i]):
                is_dom[i] = True
                break
    return [cand_indices[i] for i in range(n) if not is_dom[i]]


def compute_feasible_hypervolume(
    objectives: np.ndarray,
    feasible_mask: np.ndarray,
    ref_point: np.ndarray | tuple[float, float, float],
) -> float:
    """Compute hypervolume strictly over feasible points that dominate ref_point."""
    ref = np.asarray(ref_point, dtype=np.float64)
    if objectives.size == 0:
        return 0.0
    if not np.isfinite(objectives).all():
        raise ValueError("Objectives contain NaN or Inf.")

    valid = np.asarray(feasible_mask, dtype=bool) & np.all(objectives < ref, axis=1)
    pts = objectives[valid]
    if len(pts) == 0:
        return 0.0
    return float(HV(ref_point=ref)(pts))
