"""Phase 3-E: Formal v3 objective contract, Phase 2 objective audit, and supported-only fronts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from molgenesis.phase3.dominance import compute_hv_checked, reference_pareto_indices
from molgenesis.phase3.provenance import dict_hash


class ObjectivesV3:
    """Locked v3 objective contract loaded from configs/phase3/objectives_v3.yaml."""

    def __init__(self, obj_cfg: dict[str, Any], pol_cfg: dict[str, Any]) -> None:
        self.obj_cfg = obj_cfg
        self.pol_cfg = pol_cfg
        self.version = str(obj_cfg.get("version", "3.0.0"))
        self.reference_point = np.asarray(obj_cfg["reference_point"], dtype=np.float64)
        self.preferred_mw_target = float(obj_cfg["preferred_mw_target"])
        mw_rng = obj_cfg["preferred_mw_range"]
        self.preferred_mw_range = (float(mw_rng[0]), float(mw_rng[1]))
        self.penalty_lambda = float(obj_cfg["uncertainty_penalty_lambda"])
        self.phase2_lambda = float(obj_cfg.get("uncertainty_penalty_phase2_lambda", 0.25))
        self.permitted_primary = tuple(pol_cfg.get("applicability", {}).get("permitted_for_primary_shortlist", ["supported"]))

    def objective_hash(self) -> str:
        return dict_hash(self.obj_cfg)

    def transform(
        self,
        pred_logS: float,
        pi_half_width: float | None,
        mol_weight: float,
        max_train_tanimoto: float,
        domain_status: str,
        use_uncertainty_penalty: bool = True,
        lambda_override: float | None = None,
    ) -> dict[str, Any]:
        if not (np.isfinite(pred_logS) and np.isfinite(mol_weight) and np.isfinite(max_train_tanimoto)):
            raise ValueError("Non-finite input to ObjectivesV3.transform.")

        lam = float(lambda_override) if lambda_override is not None else self.penalty_lambda
        unc = float(pi_half_width) if (pi_half_width is not None and np.isfinite(pi_half_width)) else 0.0
        effective_logS = pred_logS - (lam * unc if use_uncertainty_penalty else 0.0)

        f1 = -effective_logS
        f2 = abs(mol_weight - self.preferred_mw_target) / 400.0
        f3 = max_train_tanimoto - 1.0

        mw_ok = self.preferred_mw_range[0] <= mol_weight <= self.preferred_mw_range[1]
        feasible_all = mw_ok and (domain_status != "unsupported")
        supported_only_feasible = mw_ok and (domain_status in self.permitted_primary)

        return {
            "objective_1": float(f1),
            "objective_2": float(f2),
            "objective_3": float(f3),
            "feasible_all": bool(feasible_all),
            "supported_only_feasible": bool(supported_only_feasible),
        }


def audit_phase2_objectives_and_fronts(
    cand_df: pd.DataFrame,
    obj_v3: ObjectivesV3,
) -> dict[str, Any]:
    """Recompute Phase 2 objective formulas, supported-only front, and hypervolume comparisons."""
    if cand_df.empty:
        return {"rows": 0, "formula_audit": {}, "hypervolume_reconciliation": [], "supported_front_df": pd.DataFrame(), "membership_df": pd.DataFrame()}

    # 1. Reverse-engineer Phase 2 objective formulas
    hw = pd.to_numeric(cand_df.get("pi_half_width", pd.Series([0.0] * len(cand_df))), errors="coerce").fillna(0.0)
    if "pi_half_width" not in cand_df.columns and {"interval_lower", "interval_upper"} <= set(cand_df.columns):
        hw = ((pd.to_numeric(cand_df["interval_upper"], errors="coerce") - pd.to_numeric(cand_df["interval_lower"], errors="coerce")) / 2.0).fillna(0.0)

    pred_col = "pred_logS" if "pred_logS" in cand_df.columns else "pred_solubility"
    sim_col = "domain_similarity" if "domain_similarity" in cand_df.columns else "max_train_tanimoto"

    # Check both blind (w=0) and penalized (w=0.25)
    f1_pen = -(cand_df[pred_col] - obj_v3.phase2_lambda * hw)
    f1_blind = -cand_df[pred_col]
    f2_exp = (cand_df["mol_weight"] - obj_v3.preferred_mw_target).abs() / 400.0
    f3_exp = cand_df[sim_col] - 1.0

    formula_rows = []
    if {"obj_solubility", "obj_size", "obj_novelty"} <= set(cand_df.columns):
        err_f1 = np.minimum((cand_df["obj_solubility"] - f1_pen).abs(), (cand_df["obj_solubility"] - f1_blind).abs()).max()
        err_f2 = (cand_df["obj_size"] - f2_exp).abs().max()
        err_f3 = (cand_df["obj_novelty"] - f3_exp).abs().max()
        formula_rows = [
            {"objective": "obj_solubility", "max_abs_diff": float(err_f1), "matches_v3_formula": bool(err_f1 < 1e-6)},
            {"objective": "obj_size", "max_abs_diff": float(err_f2), "matches_v3_formula": bool(err_f2 < 1e-6)},
            {"objective": "obj_novelty", "max_abs_diff": float(err_f3), "matches_v3_formula": bool(err_f3 < 1e-6)},
        ]

    # 2. Recompute global fronts under 3 distinct populations:
    #    - supported_only (Phase 3 primary)
    #    - feasible_all (supported + borderline)
    #    - unconstrained_all (diagnostic only)
    objs = np.column_stack([f1_pen.to_numpy(), f2_exp.to_numpy(), f3_exp.to_numpy()])
    mw_ok = (cand_df["mol_weight"] >= obj_v3.preferred_mw_range[0]) & (cand_df["mol_weight"] <= obj_v3.preferred_mw_range[1])
    dom = cand_df["domain_status"].astype(str)
    mask_supported = (dom.isin(obj_v3.permitted_primary) & mw_ok).to_numpy()
    mask_feasible = ((dom != "unsupported") & mw_ok).to_numpy()
    mask_unconstrained = np.ones(len(cand_df), dtype=bool)

    nd_supported = set(reference_pareto_indices(objs, feasible_mask=mask_supported))
    nd_feasible = set(reference_pareto_indices(objs, feasible_mask=mask_feasible))
    nd_unconstrained = set(reference_pareto_indices(objs, feasible_mask=mask_unconstrained))

    hv_rows = [
        {
            "population": "supported_only",
            "candidate_count": int(mask_supported.sum()),
            "pareto_count": len(nd_supported),
            "hypervolume": compute_hv_checked(objs, mask_supported, obj_v3.reference_point),
            "reference_point": obj_v3.reference_point.tolist(),
        },
        {
            "population": "feasible_supported_plus_borderline",
            "candidate_count": int(mask_feasible.sum()),
            "pareto_count": len(nd_feasible),
            "hypervolume": compute_hv_checked(objs, mask_feasible, obj_v3.reference_point),
            "reference_point": obj_v3.reference_point.tolist(),
        },
        {
            "population": "unconstrained_diagnostic",
            "candidate_count": int(mask_unconstrained.sum()),
            "pareto_count": len(nd_unconstrained),
            "hypervolume": compute_hv_checked(objs, mask_unconstrained, obj_v3.reference_point),
            "reference_point": obj_v3.reference_point.tolist(),
        },
    ]

    mem_df = cand_df[["canonical_smiles", "domain_status"]].copy()
    if "is_pareto" in cand_df.columns:
        mem_df["phase2_is_pareto"] = cand_df["is_pareto"].astype(bool)
    if "pareto_feasible" in cand_df.columns:
        mem_df["phase2_pareto_feasible"] = cand_df["pareto_feasible"].astype(bool)
    mem_df["v3_supported_feasible"] = mask_supported
    mem_df["v3_is_pareto_supported"] = [i in nd_supported for i in range(len(cand_df))]
    mem_df["v3_is_pareto_feasible_all"] = [i in nd_feasible for i in range(len(cand_df))]

    supported_front_df = cand_df.iloc[sorted(nd_supported)].copy()
    supported_front_df["v3_is_pareto_supported"] = True

    return {
        "rows": int(len(cand_df)),
        "formula_audit": formula_rows,
        "hypervolume_reconciliation": hv_rows,
        "supported_front_df": supported_front_df,
        "membership_df": mem_df,
    }
