"""Phase 3-E: Independent deterministic Pareto dominance and hypervolume engine."""

from __future__ import annotations

import numpy as np
from pymoo.indicators.hv import HV


def to_minimization_space(
    objectives: np.ndarray,
    directions: tuple[str, ...] | list[str] | None = None,
) -> np.ndarray:
    """Convert mixed min/max objectives into minimization space."""
    arr = np.asarray(objectives, dtype=np.float64).copy()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D objective array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Objective array contains NaN or Inf.")
    if directions is not None:
        if len(directions) != arr.shape[1]:
            raise ValueError("Length of directions must match number of objective columns.")
        for col, d in enumerate(directions):
            if d == "max":
                arr[:, col] = -arr[:, col]
            elif d != "min":
                raise ValueError(f"Invalid direction {d!r}; use 'min' or 'max'.")
    return arr


def reference_pareto_indices(
    objectives: np.ndarray,
    feasible_mask: np.ndarray | None = None,
    directions: tuple[str, ...] | list[str] | None = None,
) -> list[int]:
    """Deterministic reference non-dominated sorting (handles duplicates and exact ties)."""
    if len(objectives) == 0:
        return []
    arr = to_minimization_space(objectives, directions=directions)
    if feasible_mask is None:
        idx_pool = list(range(len(arr)))
    else:
        idx_pool = [int(i) for i in range(len(arr)) if bool(feasible_mask[i])]
    if not idx_pool:
        return []

    sub = arr[idx_pool]
    n = sub.shape[0]
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        if dominated[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if np.all(sub[j] <= sub[i]) and np.any(sub[j] < sub[i]):
                dominated[i] = True
                break
    return [idx_pool[i] for i in range(n) if not dominated[i]]


def compute_exact_2d_hv(pts_min: np.ndarray, ref_point: np.ndarray) -> float:
    """Exact 2D hypervolume in minimization space for verification against pymoo."""
    valid = pts_min[np.all(pts_min < ref_point, axis=1)]
    if len(valid) == 0:
        return 0.0
    nd = valid[reference_pareto_indices(valid)]
    ordered = nd[np.argsort(nd[:, 0])]
    hv = 0.0
    prev_y = float(ref_point[1])
    for x, y in ordered:
        if y < prev_y:
            hv += (float(ref_point[0]) - float(x)) * (prev_y - float(y))
            prev_y = float(y)
    return float(hv)


def compute_hv_checked(
    objectives: np.ndarray,
    feasible_mask: np.ndarray,
    ref_point: np.ndarray | tuple[float, ...],
) -> float:
    """Compute hypervolume over feasible points strictly dominating ref_point."""
    ref = np.asarray(ref_point, dtype=np.float64)
    if len(objectives) == 0:
        return 0.0
    arr = to_minimization_space(objectives)
    if arr.shape[1] != len(ref):
        raise ValueError("Objective dimensionality does not match reference point.")
    valid = np.asarray(feasible_mask, dtype=bool) & np.all(arr < ref, axis=1)
    pts = arr[valid]
    if len(pts) == 0:
        return 0.0
    # Deduplicate rows so duplicate insertion is strictly invariant
    pts_unique = np.unique(pts, axis=0)
    return float(HV(ref_point=ref)(pts_unique))
