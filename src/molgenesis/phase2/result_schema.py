"""Phase 8: Canonical Phase 2 candidate output schema and validation."""

from __future__ import annotations

import pandas as pd

PHASE2_CANDIDATE_COLUMNS = (
    "candidate_id",
    "run_id",
    "canonical_smiles",
    "scaffold_id",
    "generation_method",
    "source_dataset_overlap",
    "pred_logS",
    "pred_logS_unit",
    "predictor_model_hash",
    "pred_std",
    "interval_lower",
    "interval_upper",
    "domain_status",
    "domain_similarity",
    "domain_reason",
    "pareto_feasible",
    "rank_policy_version",
    "verification_tier",
    "verification_source",
    "verification_status",
    "warnings",
    "config_hash",
    "data_hash",
)


def validate_phase2_candidates_schema(df: pd.DataFrame) -> None:
    """Validate that required Phase 2 candidate columns are present and non-null where required."""
    missing = [c for c in PHASE2_CANDIDATE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"phase2_candidates.csv missing required columns: {missing}")
    if not df.empty and df["canonical_smiles"].isna().any():
        raise ValueError("canonical_smiles contains NaN values.")
