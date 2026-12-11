"""Phase 2 tests for cache accounting and fair protocol budget caps."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from molgenesis.config import load_config
from molgenesis.phase2.candidate_constraints import Phase2CandidateEvaluator
from molgenesis.phase2.domain import ApplicabilityDomainPolicy
from molgenesis.phase2.objective_contract import ObjectiveContract
from molgenesis.phase2.prediction_metrics import tune_and_evaluate_task_phase2
from molgenesis.uncertainty import ConformalCalibrator


def test_evaluator_cache_hits_and_protocol_b_cap(tmp_path: Path) -> None:
    cfg = load_config("configs/phase2_smoke.yaml")
    cfg["phase2"]["predictor"]["max_epochs"] = 1
    cfg["phase2"]["predictor"]["ensemble_size"] = 1

    smiles = [
        "CCO", "CCCO", "CCCCO", "c1ccccc1", "Oc1ccccc1", "Nc1ccccc1",
        "c1ccncc1", "C1CCCCC1", "CC(=O)O", "CCC(=O)O", "CC(=O)N", "c1ccc2ccccc2c1",
    ]
    df = pd.DataFrame(
        {
            "molecule_id": [f"m{i}" for i in range(len(smiles))],
            "original_smiles": smiles,
            "canonical_smiles": smiles,
            "scaffold_id": [f"s{i}" for i in range(len(smiles))],
            "task": ["esol"] * len(smiles),
            "target": np.linspace(-0.2, -3.0, len(smiles)),
            "unit": ["log10(mol/L)"] * len(smiles),
            "split": ["train"] * 8 + ["val"] * 2 + ["test"] * 2,
            "val_role": ["none"] * 8 + ["val_select", "val_cal"] + ["none"] * 2,
            "source": ["esol"] * len(smiles),
        }
    )
    p2_dir = tmp_path / "phase2"
    summary = tune_and_evaluate_task_phase2("esol", df, cfg, p2_dir, torch.device("cpu"))
    cal = ConformalCalibrator.fit(np.arange(15, dtype=float), np.zeros(15), None, alpha=0.10)
    policy = ApplicabilityDomainPolicy(smiles[:8])
    contract = ObjectiveContract()

    ev = Phase2CandidateEvaluator(
        task="esol",
        predictor_summary=summary,
        phase2_dir=p2_dir,
        calibrator=cal,
        domain_policy=policy,
        contract=contract,
        known_smiles_sources={},
        cfg=cfg,
        device=torch.device("cpu"),
        protocol="B_equal_unique",
        budget_limit=2,
    )
    ev.evaluate_smiles("CCO")
    ev.evaluate_smiles("CCO")  # cache hit
    assert ev.attempted_proposals == 2
    assert ev.cache_hits == 1
    assert ev.unique_predictor_calls == 1
    assert not ev.budget_exhausted()

    ev.evaluate_smiles("Oc1ccccc1")
    assert ev.unique_predictor_calls == 2
    assert ev.budget_exhausted()
