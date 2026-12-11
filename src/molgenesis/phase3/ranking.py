"""Phase 3-G: Deterministic evidence-gated shortlisting and full export schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.phase2.diverse_selection import select_diverse_feasible
from molgenesis.phase3.chemistry_identity import ChemistryIdentityPolicy
from molgenesis.phase3.dominance import reference_pareto_indices
from molgenesis.phase3.objectives import ObjectivesV3
from molgenesis.phase3.schema import PHASE3_SHORTLIST_COLUMNS, validate_shortlist_schema


def build_phase3_shortlists(
    cand_df: pd.DataFrame,
    pol_cfg: dict[str, Any],
    obj_cfg: dict[str, Any],
    identity_policy: ChemistryIdentityPolicy,
    train_smiles: set[str],
    output_dir: str | Path,
    control_df: pd.DataFrame | None = None,
    run_id: str = "phase3_run",
    model_hash: str = "",
    data_hash: str = "",
) -> dict[str, Any]:
    """Apply hard exclusion rules, build supported-only front, exploration (<=50), and priority (12) views."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    obj_v3 = ObjectivesV3(obj_cfg, pol_cfg)
    rank_cfg = pol_cfg.get("ranking", {})
    exp_cap = int(rank_cfg.get("shortlist_exploration_cap", 50))
    prio_mix = rank_cfg.get("priority_mix", {"strong_front": 6, "high_disagreement": 3, "independent_controls": 3})
    exclude_train = bool(pol_cfg.get("novelty", {}).get("exclude_training_identity_matches", True))

    if cand_df.empty:
        empty = pd.DataFrame(columns=list(PHASE3_SHORTLIST_COLUMNS))
        for fname in ("phase3_shortlist.csv", "exploration_shortlist.csv", "validation_priority.csv", "supported_only_front.csv", "uncertainty_study_set.csv"):
            atomic_write_text(out / fname, empty.to_csv(index=False))
        return {"eligible": 0, "exploration": 0, "validation_priority": 0}

    pred_col = "pred_logS" if "pred_logS" in cand_df.columns else "pred_solubility"
    sim_col = "domain_similarity" if "domain_similarity" in cand_df.columns else "max_train_tanimoto"

    # Normalize & deduplicate
    norm_rows = []
    excluded_rows = []
    seen_iso: set[str] = set()

    for idx, r in cand_df.iterrows():
        smi_raw = str(r.get("canonical_smiles", ""))
        ident = identity_policy.normalize(smi_raw)
        if not ident.valid or not ident.canonical_isomeric_smiles:
            excluded_rows.append({"canonical_smiles": smi_raw, "exclusion_reason": f"invalid_identity:{ident.error}"})
            continue
        can_iso = ident.canonical_isomeric_smiles
        if can_iso in seen_iso:
            excluded_rows.append({"canonical_smiles": can_iso, "exclusion_reason": "duplicate_canonical_identity"})
            continue
        seen_iso.add(can_iso)

        pred_v = pd.to_numeric(r.get(pred_col), errors="coerce")
        mw_v = pd.to_numeric(r.get("mol_weight", ident.mol_weight), errors="coerce")
        sim_v = pd.to_numeric(r.get(sim_col, 0.0), errors="coerce")
        if not (np.isfinite(pred_v) and np.isfinite(mw_v) and np.isfinite(sim_v)):
            excluded_rows.append({"canonical_smiles": can_iso, "exclusion_reason": "nonfinite_prediction_or_descriptor"})
            continue

        in_train = can_iso in train_smiles or str(r.get("source_dataset_overlap", "")).endswith("_train")
        dom_st = str(r.get("domain_status", "unsupported"))
        lo = r.get("interval_lower", r.get("pi_lower"))
        hi = r.get("interval_upper", r.get("pi_upper"))
        hw = r.get("pi_half_width")
        if pd.isna(hw) and pd.notna(lo) and pd.notna(hi):
            hw = (float(hi) - float(lo)) / 2.0
        hw_val = float(hw) if pd.notna(hw) else None

        t_obj = obj_v3.transform(float(pred_v), hw_val, float(mw_v), float(sim_v), dom_st)
        disagree = float(r.get("cross_model_std", r.get("pred_std", 0.0))) if pd.notna(r.get("cross_model_std", r.get("pred_std", 0.0))) else 0.0

        if dom_st == "unsupported":
            excl_reason = "unsupported_applicability_domain"
        elif exclude_train and in_train:
            excl_reason = "training_dataset_overlap"
        elif not t_obj["supported_only_feasible"]:
            excl_reason = f"excluded_by_policy:{dom_st}_mw_{mw_v:.1f}"
        else:
            excl_reason = ""

        gen_ov = str(r.get("source_dataset_overlap", "none"))
        ev_class = "E2_REFERENCE_IDENTITY" if in_train else ("E1_MODEL_AGREEMENT" if (disagree <= 0.75 and dom_st == "supported") else "E0_COMPUTATIONAL_ONLY")
        val_ind = "training_overlap" if in_train else "unknown"

        norm_rows.append(
            {
                "candidate_id": f"{run_id}_p3_{idx:05d}",
                "canonical_smiles": can_iso,
                "isomeric_smiles": can_iso,
                "inchikey_if_available": ident.inchikey_if_available or "UNAVAILABLE",
                "original_source_run_id": str(r.get("run_id", r.get("original_source_run_id", run_id))),
                "generation_method": str(r.get("generation_method", r.get("method", "unknown"))),
                "model_hash": str(r.get("predictor_model_hash", model_hash)),
                "data_hash": str(r.get("data_hash", data_hash)),
                "objective_version": obj_v3.version,
                "ranking_policy_version": str(pol_cfg.get("version", "3.0.0")),
                "selection_seed": int(r.get("selection_seed", r.get("seed", 42))) if pd.notna(r.get("selection_seed", r.get("seed", 42))) else 42,
                "is_supported": dom_st == "supported" and not excl_reason,
                "applicability_similarity": float(sim_v),
                "pred_logS": float(pred_v),
                "pred_logS_unit": "log10(mol/L)",
                "interval_lower": float(lo) if pd.notna(lo) else np.nan,
                "interval_upper": float(hi) if pd.notna(hi) else np.nan,
                "interval_coverage_nominal": 0.90 if pd.notna(lo) else np.nan,
                "interval_calibration_population": "val_cal",
                "interval_validity_warning": "NOT_VALIDATED_UNDER_SELECTION",
                "objective_1": t_obj["objective_1"],
                "objective_2": t_obj["objective_2"],
                "objective_3": t_obj["objective_3"],
                "is_pareto_supported": False,
                "rank_within_policy": -1,
                "rank_stability": "NOT_COMPUTED",
                "scaffold_id": ident.scaffold_id,
                "model_disagreement": disagree,
                "training_overlap": bool(in_train),
                "generator_dataset_overlap": "moses" in gen_ov,
                "pubchem_identity_status": "NOT_QUERIED",
                "external_reference_status": "UNAVAILABLE",
                "measured_logS": np.nan,
                "measured_logS_conditions": "",
                "measured_logS_source": "",
                "validation_independence": val_ind,
                "evidence_class": ev_class,
                "selection_reason": "eligible_supported" if not excl_reason else "",
                "exclusion_reason": excl_reason,
                "caution_flags": "COMPUTATIONAL_HYPOTHESIS_ONLY" + (";BORDERLINE_DOMAIN" if dom_st == "borderline" else ""),
                "_eligible": excl_reason == "",
                "_dom": dom_st,
                "_in_train": in_train,
            }
        )

    all_df = pd.DataFrame(norm_rows)
    if all_df.empty:
        empty = pd.DataFrame(columns=list(PHASE3_SHORTLIST_COLUMNS))
        atomic_write_text(out / "phase3_shortlist.csv", empty.to_csv(index=False))
        return {"eligible": 0, "exploration": 0, "validation_priority": 0}

    # Recompute supported-only Pareto front strictly on eligible rows
    elig_mask = all_df["_eligible"].to_numpy(dtype=bool)
    objs = all_df[["objective_1", "objective_2", "objective_3"]].to_numpy(dtype=np.float64)
    nd_supp = set(reference_pareto_indices(objs, feasible_mask=elig_mask))
    all_df["is_pareto_supported"] = [i in nd_supp for i in range(len(all_df))]

    elig_df = all_df[elig_mask].sort_values(["is_pareto_supported", "objective_1"], ascending=[False, True]).reset_index(drop=True)
    elig_df["rank_within_policy"] = list(range(1, len(elig_df) + 1))

    # Exploration shortlist (<=50 diverse supported)
    div_idx = select_diverse_feasible(elig_df["canonical_smiles"].tolist(), [True] * len(elig_df), k=exp_cap) if not elig_df.empty else []
    exp_df = elig_df.iloc[div_idx].copy() if div_idx else elig_df.head(0).copy()
    if not exp_df.empty:
        exp_df["selection_reason"] = "diverse_supported_exploration"

    # Validation priority list (target 12 = 6 strong front + 3 supported disagreement + 3 held-out controls)
    prio_parts = []
    n_front = int(prio_mix.get("strong_front", 6))
    n_dis = int(prio_mix.get("high_disagreement", 3))
    n_ctrl = int(prio_mix.get("independent_controls", 3))

    front_sub = elig_df[elig_df["is_pareto_supported"]].head(n_front).copy()
    if not front_sub.empty:
        front_sub["selection_reason"] = "priority_strong_supported_front"
        prio_parts.append(front_sub)

    used = set(front_sub["canonical_smiles"].tolist())
    rem = elig_df[~elig_df["canonical_smiles"].isin(used)].sort_values("model_disagreement", ascending=False).head(n_dis).copy()
    if not rem.empty:
        rem["selection_reason"] = "priority_supported_model_disagreement"
        prio_parts.append(rem)

    if control_df is not None and not control_df.empty:
        # Independent held-out test controls ONLY (never train!)
        ctrl_sub = control_df[control_df["split"] == "test"].head(n_ctrl)
        ctrl_rows = []
        for c_i, cr in ctrl_sub.iterrows():
            c_ident = identity_policy.normalize(str(cr["canonical_smiles"]))
            if not c_ident.valid or not c_ident.canonical_isomeric_smiles:
                continue
            ctrl_rows.append(
                {
                    "candidate_id": f"{run_id}_ctrl_{c_i:03d}",
                    "canonical_smiles": c_ident.canonical_isomeric_smiles,
                    "isomeric_smiles": c_ident.canonical_isomeric_smiles,
                    "inchikey_if_available": c_ident.inchikey_if_available or "UNAVAILABLE",
                    "original_source_run_id": "heldout_test_control",
                    "generation_method": "independent_test_control",
                    "model_hash": model_hash,
                    "data_hash": data_hash,
                    "objective_version": obj_v3.version,
                    "ranking_policy_version": str(pol_cfg.get("version", "3.0.0")),
                    "selection_seed": 42,
                    "is_supported": True,
                    "applicability_similarity": 1.0,
                    "pred_logS": float(cr.get("y_pred", np.nan)) if pd.notna(cr.get("y_pred", np.nan)) else np.nan,
                    "pred_logS_unit": "log10(mol/L)",
                    "interval_lower": np.nan,
                    "interval_upper": np.nan,
                    "interval_coverage_nominal": np.nan,
                    "interval_calibration_population": "none",
                    "interval_validity_warning": "HELD_OUT_CONTROL",
                    "objective_1": np.nan,
                    "objective_2": np.nan,
                    "objective_3": np.nan,
                    "is_pareto_supported": False,
                    "rank_within_policy": 0,
                    "rank_stability": "CONTROL",
                    "scaffold_id": c_ident.scaffold_id,
                    "model_disagreement": 0.0,
                    "training_overlap": False,
                    "generator_dataset_overlap": False,
                    "pubchem_identity_status": "NOT_QUERIED",
                    "external_reference_status": "HELD_OUT_TEST_LABEL",
                    "measured_logS": float(cr["target"]) if pd.notna(cr.get("target")) else np.nan,
                    "measured_logS_conditions": "ESOL_benchmark_25C",
                    "measured_logS_source": "MoleculeNet_ESOL_test",
                    "validation_independence": "independent_holdout",
                    "evidence_class": "E4_EXPERIMENTAL_MEASUREMENT",
                    "selection_reason": "priority_independent_heldout_control",
                    "exclusion_reason": "",
                    "caution_flags": "CONTROL_REFERENCE",
                }
            )
        if ctrl_rows:
            prio_parts.append(pd.DataFrame(ctrl_rows))

    prio_df = pd.concat(prio_parts, ignore_index=True) if prio_parts else elig_df.head(0).copy()

    # Diagnostic borderline uncertainty study set (explicitly NOT verified)
    unc_study_df = all_df[(all_df["_dom"] == "borderline") & (~all_df["_in_train"])].head(25).copy()
    if not unc_study_df.empty:
        unc_study_df["selection_reason"] = "diagnostic_borderline_uncertainty_study"

    drop_priv = ["_eligible", "_dom", "_in_train"]
    for df_obj in (elig_df, exp_df, prio_df, unc_study_df):
        df_obj.drop(columns=drop_priv, errors="ignore", inplace=True)

    # Ensure exact schema columns and validate
    for name, df_obj in [
        ("phase3_shortlist.csv", elig_df),
        ("exploration_shortlist.csv", exp_df),
        ("validation_priority.csv", prio_df),
        ("supported_only_front.csv", elig_df[elig_df["is_pareto_supported"]]),
        ("uncertainty_study_set.csv", unc_study_df),
    ]:
        out_df = df_obj.reindex(columns=list(PHASE3_SHORTLIST_COLUMNS))
        validate_shortlist_schema(out_df)
        atomic_write_text(out / name, out_df.to_csv(index=False))

    atomic_write_text(out / "excluded_candidates.csv", pd.DataFrame(excluded_rows).to_csv(index=False))
    summary = {
        "eligible_supported": int(len(elig_df)),
        "supported_pareto_count": int(elig_df["is_pareto_supported"].sum()),
        "exploration_count": int(len(exp_df)),
        "validation_priority_count": int(len(prio_df)),
        "uncertainty_study_count": int(len(unc_study_df)),
        "excluded_count": int(len(excluded_rows)),
    }
    atomic_write_json(out / "shortlist_summary.json", summary)
    return summary
