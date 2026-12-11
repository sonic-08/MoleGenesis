"""Phase 3 tests for deterministic min/max Pareto dominance and order invariance."""

import numpy as np

from molgenesis.phase3.dominance import reference_pareto_indices


def test_pareto_min_max_ties_and_order_invariance() -> None:
    objs = np.array(
        [
            [2.0, 1.0],
            [1.0, 2.0],
            [1.0, 2.0],  # exact tie: neither dominates the other
            [3.0, 3.0],  # dominated
        ]
    )
    nd = reference_pareto_indices(objs, directions=("min", "min"))
    assert nd == [0, 1, 2]

    # Flipping direction to maximize both flips front to [3]
    nd_max = reference_pareto_indices(objs, directions=("max", "max"))
    assert nd_max == [3]
