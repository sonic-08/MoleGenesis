"""Unit tests for Pareto dominance, diversity selection, and hypervolume."""

import numpy as np

from molgenesis.evaluation import compute_hypervolume
from molgenesis.search import pareto_non_dominated_indices, select_diverse_subset


def test_pareto_non_dominated_indices() -> None:
    objs = np.array(
        [
            [1.0, 2.0, 0.0],  # non-dominated
            [2.0, 1.0, 0.0],  # non-dominated
            [2.0, 2.5, 0.0],  # dominated by both
            [0.5, 3.0, 0.0],  # non-dominated
        ]
    )
    nd = pareto_non_dominated_indices(objs)
    assert nd == [0, 1, 3]


def test_diverse_subset_and_hypervolume() -> None:
    smiles = ["CCO", "CCCO", "c1ccccc1", "Oc1ccccc1", "CC(=O)O"]
    sel = select_diverse_subset(smiles, k=3)
    assert len(sel) == 3 and len(set(sel)) == 3

    pts = np.array([[1.0, 0.5, -0.8], [2.0, 0.3, -0.5]])
    hv = compute_hypervolume(pts, ref_point=np.array([6.0, 1.5, 0.0]))
    assert hv > 0.0
    assert compute_hypervolume(np.zeros((0, 3))) == 0.0
