"""Phase 3 tests for analytical 2D hypervolume agreement, duplicate invariance, and monotonicity."""

import numpy as np

from molgenesis.phase3.dominance import compute_exact_2d_hv, compute_hv_checked


def test_exact_2d_hv_and_monotonicity() -> None:
    pts = np.array([[1.0, 3.0], [2.0, 1.0], [2.5, 2.5]])
    ref = np.array([4.0, 4.0])
    # Exact area: (4-1)*(4-3) + (4-2)*(3-1) = 3 + 4 = 7.0
    exact = compute_exact_2d_hv(pts, ref)
    pymoo_hv = compute_hv_checked(pts, np.array([True, True, True]), ref)
    assert np.isclose(exact, 7.0)
    assert np.isclose(pymoo_hv, 7.0)

    # Duplicate insertion & row shuffling leave HV invariant
    pts_dup = np.vstack([pts[::-1], pts[0:1]])
    assert np.isclose(compute_hv_checked(pts_dup, np.ones(len(pts_dup), dtype=bool), ref), 7.0)

    # Adding a feasible nondominated point strictly increases HV
    pts_add = np.vstack([pts, [0.5, 3.5]])
    assert compute_hv_checked(pts_add, np.ones(len(pts_add), dtype=bool), ref) > 7.0
