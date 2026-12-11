"""Phase 2 tests for candidate export schema, verification ledger, and HTML sanitization."""

from pathlib import Path

import pandas as pd

from molgenesis.config import load_config
from molgenesis.phase2.verification import build_verified_candidate_ledger
from scripts.build_dashboard_phase2 import build_dashboard_phase2


def test_verification_ledger_and_dashboard_xss_escaping(tmp_path: Path) -> None:
    cfg = load_config("configs/phase2_smoke.yaml")
    p2_dir = tmp_path / "phase2"
    cand_df = pd.DataFrame(
        {
            "canonical_smiles": ["CCO"],
            "scaffold_id": ["ACYCLIC::CCO"],
            "generation_method": ["nsga2_uncertainty"],
            "source_dataset_overlap": ["none"],
            "pred_logS": [-0.4],
            "pred_logS_unit": ["log10(mol/L)"],
            "predictor_model_hash": ["abc123"],
            "pred_ridge": [-0.5],
            "pred_rf": [-0.4],
            "pred_gnn": [-0.45],
            "pred_std": [0.05],
            "interval_lower": [-1.0],
            "interval_upper": [0.2],
            "domain_status": ["supported"],
            "domain_similarity": [0.85],
            "domain_reason": ["within_domain"],
            "pareto_feasible": [True],
            "is_pareto": [True],
            "is_diverse_representative": [True],
            "mol_weight": [46.07],
            "clogp": [-0.0],
            "tpsa": [20.23],
            "obj_solubility": [0.4],
            "obj_size": [0.58],
            "obj_novelty": [-0.15],
            "warnings": ["<script>alert('xss')</script>"],
        }
    )
    ledger = build_verified_candidate_ledger(
        cand_df, tmp_path, p2_dir, run_id="test_run", cfg_hash="cfg1", data_hash="dat1"
    )
    assert ledger["shortlist_count"] == 1
    assert (p2_dir / "verification" / "phase2_candidates.csv").exists()

    dash_path = build_dashboard_phase2(tmp_path, cfg)
    html_text = dash_path.read_text(encoding="utf-8")
    assert "<script>alert('xss')</script>" not in html_text
    assert "&lt;script&gt;alert" in html_text
    assert "Not available" in html_text
