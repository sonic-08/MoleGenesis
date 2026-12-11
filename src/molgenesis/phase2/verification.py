"""Phase 8: Candidate triage, Tier 0-2 verification ledger, and cross-model consistency."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.phase2.result_schema import PHASE2_CANDIDATE_COLUMNS, validate_phase2_candidates_schema

RANK_POLICY_VERSION = "2.0.0"


def build_verified_candidate_ledger(
    cand_df: pd.DataFrame,
    workdir: str | Path,
    out_dir: str | Path,
    run_id: str,
    cfg_hash: str,
    data_hash: str,
    top_k_shortlist: int = 25,
) -> dict[str, Any]:
    """Assign Tier 0-2 verification provenance without fabricating experimental results."""
    wd = Path(workdir)
    out = Path(out_dir)

    # Load all MoleculeNet splits/raw datasets to check Tier 2 reference overlap carefully
    ref_measurements: dict[str, dict[str, Any]] = {}
    esol_split_p = wd / "splits" / "esol.csv"
    if esol_split_p.exists():
        esol_df = pd.read_csv(esol_split_p)
        for _, row in esol_df.iterrows():
            ref_measurements[str(row["canonical_smiles"])] = {
                "target": float(row["target"]),
                "unit": str(row.get("unit", "log10(mol/L)")),
                "split": str(row["split"]),
                "source": f"MoleculeNet_ESOL_{row['split']}",
            }

    if cand_df.empty:
        empty_df = pd.DataFrame(columns=list(PHASE2_CANDIDATE_COLUMNS))
        p = out / "verification" / "phase2_candidates.csv"
        atomic_write_text(p, empty_df.to_csv(index=False))
        ledger = {"run_id": run_id, "shortlist_count": 0, "tier_counts": {}, "candidates_path": str(p)}
        atomic_write_json(out / "verification" / "validation_ledger.json", ledger)
        return ledger

    # Prioritize feasible Pareto + diverse representatives first
    sort_cols = ["pareto_feasible", "is_pareto", "is_diverse_representative", "pred_logS"]
    for c in sort_cols:
        if c not in cand_df.columns:
            cand_df[c] = False
    ordered = cand_df.sort_values(sort_cols, ascending=[False, False, False, False]).drop_duplicates("canonical_smiles").reset_index(drop=True)

    rows = []
    tier_counts: dict[str, int] = {}
    for idx, r in ordered.iterrows():
        smi = str(r["canonical_smiles"])
        preds = [float(r.get("pred_ridge", r["pred_logS"])), float(r.get("pred_rf", r["pred_logS"])), float(r.get("pred_gnn", r["pred_logS"]))]
        cross_std = float(np.std(preds))

        ref = ref_measurements.get(smi)
        if ref is not None:
            tier = "Tier 2"
            v_src = ref["source"]
            v_status = f"matched_reference_esol={ref['target']:.3f} ({ref['split']})"
            overlap = f"esol_{ref['split']}"
        elif cross_std <= 0.75 and r.get("domain_status") != "unsupported":
            tier = "Tier 1"
            v_src = "ridge+rf+gnn_consensus"
            v_status = f"cross_model_consistent_std={cross_std:.3f};unverified_hypothesis"
            overlap = str(r.get("source_dataset_overlap", "none"))
        else:
            tier = "Tier 0"
            v_src = "computational_hypothesis_only"
            v_status = "unverified_hypothesis"
            overlap = str(r.get("source_dataset_overlap", "none"))

        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        row_dict = {
            "candidate_id": f"{run_id}_cand_{idx:04d}",
            "run_id": run_id,
            "canonical_smiles": smi,
            "scaffold_id": r["scaffold_id"],
            "generation_method": r.get("generation_method", "unknown"),
            "source_dataset_overlap": overlap,
            "pred_logS": float(r["pred_logS"]),
            "pred_logS_unit": r.get("pred_logS_unit", "log10(mol/L)"),
            "predictor_model_hash": r.get("predictor_model_hash", ""),
            "pred_std": float(r.get("pred_std", 0.0)),
            "interval_lower": r.get("interval_lower"),
            "interval_upper": r.get("interval_upper"),
            "domain_status": r.get("domain_status", "unsupported"),
            "domain_similarity": float(r.get("domain_similarity", 0.0)),
            "domain_reason": r.get("domain_reason", ""),
            "pareto_feasible": bool(r.get("pareto_feasible", False)),
            "rank_policy_version": RANK_POLICY_VERSION,
            "verification_tier": tier,
            "verification_source": v_src,
            "verification_status": v_status,
            "warnings": r.get("warnings", ""),
            "config_hash": cfg_hash,
            "data_hash": data_hash,
            # Preserve legacy-friendly columns as well
            "mol_weight": r.get("mol_weight"),
            "clogp": r.get("clogp"),
            "tpsa": r.get("tpsa"),
            "is_pareto": bool(r.get("is_pareto", False)),
            "is_diverse_representative": bool(r.get("is_diverse_representative", False)),
            "obj_solubility": r.get("obj_solubility"),
            "obj_size": r.get("obj_size"),
            "obj_novelty": r.get("obj_novelty"),
            "cross_model_std": cross_std,
        }
        rows.append(row_dict)

    out_df = pd.DataFrame(rows)
    validate_phase2_candidates_schema(out_df)

    cand_path = out / "verification" / "phase2_candidates.csv"
    atomic_write_text(cand_path, out_df.to_csv(index=False))

    shortlist_df = out_df[out_df["pareto_feasible"]].head(top_k_shortlist)
    short_path = out / "verification" / "shortlist_candidates.csv"
    atomic_write_text(short_path, shortlist_df.to_csv(index=False))

    ledger = {
        "run_id": run_id,
        "total_unique_candidates": int(len(out_df)),
        "feasible_count": int(out_df["pareto_feasible"].sum()),
        "shortlist_count": int(len(shortlist_df)),
        "tier_counts": tier_counts,
        "candidates_path": str(cand_path),
        "shortlist_path": str(short_path),
        "note": "Tier 4 (experimental lab verification) is never claimed without external empirical records.",
    }
    atomic_write_json(out / "verification" / "validation_ledger.json", ledger)
    return ledger
