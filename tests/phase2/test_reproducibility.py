"""Phase 2 tests for Phase2GNN numerical checks and seeded determinism."""

import torch

from molgenesis.phase2.prediction_metrics import run_gnn_debug_checks


def test_phase2_gnn_debug_checks() -> None:
    res = run_gnn_debug_checks(torch.device("cpu"))
    assert res["passed"] is True
    assert res["all_gradients_finite"] is True
    assert res["permutation_max_diff"] < 1e-4
    assert res["single_vs_batch_max_diff"] < 1e-4
