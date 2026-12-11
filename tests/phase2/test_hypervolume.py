"""Phase 2 tests for Pareto dominance and feasible-only hypervolume invariants."""

import numpy as np

from molgenesis.phase2.pareto import compute_feasible_hypervolume, pareto_front_indices


def test_feasible_hypervolume_excludes_infeasible_and_is_permutation_invariant() -> None:
    objs = np.array(
        [
            [2.0, 0.2, -0.5],  # feasible Pareto
            [3.0, 0.1, -0.6],  # feasible Pareto
            [4.0, 0.4, -0.3],  # dominated
            [0.1, 0.05, -0.9], # infeasible OOD point that would cheat if included
        ]
    )
    feas = np.array([True, True, True, False])
    ref = np.array([6.0, 1.0, 0.0])

    nd = pareto_front_indices(objs, feasible_mask=feas)
    assert nd == [0, 1]

    hv1 = compute_feasible_hypervolume(objs, feas, ref)
    perm = [2, 0, 3, 1]
    hv2 = compute_feasible_hypervolume(objs[perm], feas[perm], ref)
    assert np.isclose(hv1, hv2)

    # Improving a feasible Pareto point must strictly increase HV
    objs_imp = objs.copy()
    objs_imp[0, 0] = 1.0
    hv_imp = compute_feasible_hypervolume(objs_imp, feas, ref)
    assert hv_imp > hv1
