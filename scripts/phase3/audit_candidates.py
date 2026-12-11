"""Phase 3-B CLI: Audit candidate CSV identity, duplicates, and evidence ontology mapping."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.phase3.chemistry_identity import ChemistryIdentityPolicy
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.runtime import configure_logging


def audit_candidate_table(
    cand_df: pd.DataFrame,
    policy: ChemistryIdentityPolicy,
) -> tuple[pd.DataFrame, dict]:
    """Standardize candidate structures, check duplicates, and map legacy tiers to Phase 3 ontology."""
    rows = []
    seen_iso: set[str] = set()
    invalid_cnt = 0
    dup_cnt = 0
    tier_contradictions = 0

    for idx, r in cand_df.iterrows():
        raw_smi = str(r.get("canonical_smiles", ""))
        ident = policy.normalize(raw_smi)
        if not ident.valid:
            invalid_cnt += 1
        elif ident.canonical_isomeric_smiles in seen_iso:
            dup_cnt += 1
        elif ident.canonical_isomeric_smiles:
            seen_iso.add(ident.canonical_isomeric_smiles)

        overlap = str(r.get("source_dataset_overlap", "none"))
        legacy_tier = str(r.get("verification_tier", "Tier 0"))
        dom_status = str(r.get("domain_status", "unsupported"))

        if overlap.endswith("_train"):
            val_ind = "training_overlap"
            ev_class = "E2_REFERENCE_IDENTITY"
            if legacy_tier == "Tier 2":
                tier_contradictions += 1  # Phase 2 labeled train matches Tier 2 without independence tag
        elif overlap.endswith("_test") or overlap.endswith("_val"):
            val_ind = "independent_holdout"
            ev_class = "E2_REFERENCE_IDENTITY"
        elif legacy_tier == "Tier 1" and dom_status != "unsupported":
            val_ind = "unknown"
            ev_class = "E1_MODEL_AGREEMENT"
        else:
            val_ind = "unknown"
            ev_class = "E0_COMPUTATIONAL_ONLY"

        rows.append(
            {
                "row_index": idx,
                "original_smiles": raw_smi,
                "valid_identity": ident.valid,
                "identity_error": ident.error,
                "canonical_isomeric_smiles": ident.canonical_isomeric_smiles,
                "connectivity_smiles": ident.connectivity_smiles,
                "tautomer_canonical_smiles": ident.tautomer_canonical_smiles,
                "inchikey_if_available": ident.inchikey_if_available,
                "molecular_formula": ident.molecular_formula,
                "scaffold_id": ident.scaffold_id,
                "domain_status": dom_status,
                "legacy_verification_tier": legacy_tier,
                "source_dataset_overlap": overlap,
                "evidence_class": ev_class,
                "validation_independence": val_ind,
            }
        )

    out_df = pd.DataFrame(rows)
    summary = {
        "total_rows": int(len(cand_df)),
        "valid_identities": int(len(cand_df) - invalid_cnt),
        "invalid_identities": int(invalid_cnt),
        "duplicate_isomeric_identities": int(dup_cnt),
        "legacy_tier2_training_overlap_flagged": int(tier_contradictions),
        "evidence_class_counts": out_df["evidence_class"].value_counts().to_dict() if not out_df.empty else {},
        "validation_independence_counts": out_df["validation_independence"].value_counts().to_dict() if not out_df.empty else {},
        "identity_policy_hash": policy.policy_hash(),
    }
    return out_df, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit candidate structures and evidence ontology.")
    parser.add_argument("--candidates", type=str, required=True, help="Path to candidate CSV.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 3 YAML config.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for audits.")
    args = parser.parse_args()

    logger = configure_logging()
    cand_p = Path(args.candidates)
    if not cand_p.exists():
        logger.error("Candidates CSV not found: %s", cand_p)
        return 1

    cfg = load_yaml_dict(args.config)
    pol_cfg = load_yaml_dict(cfg["policy_config"])
    policy = ChemistryIdentityPolicy.from_policy_config(pol_cfg)

    df = pd.read_csv(cand_p)
    audited_df, summary = audit_candidate_table(df, policy)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_dir / "candidate_identity_audit.csv", audited_df.to_csv(index=False))
    atomic_write_json(out_dir / "candidate_audit_summary.json", summary)
    logger.info("Candidate identity audit complete: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
