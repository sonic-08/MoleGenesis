"""Phase 3 evidence ontology, validation independence states, and candidate export schema."""

from __future__ import annotations

import pandas as pd

EVIDENCE_CLASSES = (
    "E0_COMPUTATIONAL_ONLY",
    "E1_MODEL_AGREEMENT",
    "E2_REFERENCE_IDENTITY",
    "E3_INDEPENDENT_CALCULATION",
    "E4_EXPERIMENTAL_MEASUREMENT",
)

VALIDATION_INDEPENDENCE_STATES = (
    "training_overlap",
    "model_selection_overlap",
    "independent_holdout",
    "independent_external",
    "unknown",
)

PROVENANCE_STATES = (
    "REPORTED",
    "RECOMPUTED",
    "REPRODUCED",
    "EXTERNAL_REFERENCE",
    "UNAVAILABLE",
)

PHASE3_SHORTLIST_COLUMNS = (
    "candidate_id",
    "canonical_smiles",
    "isomeric_smiles",
    "inchikey_if_available",
    "original_source_run_id",
    "generation_method",
    "model_hash",
    "data_hash",
    "objective_version",
    "ranking_policy_version",
    "selection_seed",
    "is_supported",
    "applicability_similarity",
    "pred_logS",
    "pred_logS_unit",
    "interval_lower",
    "interval_upper",
    "interval_coverage_nominal",
    "interval_calibration_population",
    "interval_validity_warning",
    "objective_1",
    "objective_2",
    "objective_3",
    "is_pareto_supported",
    "rank_within_policy",
    "rank_stability",
    "scaffold_id",
    "model_disagreement",
    "training_overlap",
    "generator_dataset_overlap",
    "pubchem_identity_status",
    "external_reference_status",
    "measured_logS",
    "measured_logS_conditions",
    "measured_logS_source",
    "validation_independence",
    "evidence_class",
    "selection_reason",
    "exclusion_reason",
    "caution_flags",
)


def validate_shortlist_schema(df: pd.DataFrame) -> None:
    missing = [c for c in PHASE3_SHORTLIST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Phase 3 shortlist missing required columns: {missing}")
    if not df.empty:
        bad_ev = set(df["evidence_class"].astype(str)) - set(EVIDENCE_CLASSES)
        if bad_ev:
            raise ValueError(f"Invalid evidence_class values: {bad_ev}")
        bad_ind = set(df["validation_independence"].astype(str)) - set(VALIDATION_INDEPENDENCE_STATES)
        if bad_ind:
            raise ValueError(f"Invalid validation_independence values: {bad_ind}")
