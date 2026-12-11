"""Phase 3-G CLI: Ranking and Pareto-front sensitivity study under policy perturbations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.phase3.dominance import reference_pareto_indices
from molgenesis.phase3.objectives import ObjectivesV3
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.runtime import configure_logging


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantify Pareto front and top-K rank stability under perturbations.")
    parser.add_argument("--candidates", type=str, required=True, help="Candidates CSV.")
    parser.add_argument("--objective-config", type=str, default="configs/phase3/objectives_v3.yaml")
    parser.add_argument("--policy", type=str, default="configs/phase3/candidate_policy_v3.yaml")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory.")
    args = parser.parse_args()

    logger = configure_logging()
    cand_p = Path(args.candidates)
    if not cand_p.exists():
        logger.error("Candidates CSV missing: %s", cand_p)
        return 1

    df = pd.read_csv(cand_p).drop_duplicates("canonical_smiles").reset_index(drop=True)
    obj_cfg = load_yaml_dict(args.objective_config)
    pol_cfg = load_yaml_dict(args.policy)
    obj_v3 = ObjectivesV3(obj_cfg, pol_cfg)

    pred_col = "pred_logS" if "pred_logS" in df.columns else "pred_solubility"
    sim_col = "domain_similarity" if "domain_similarity" in df.columns else "max_train_tanimoto"
    hw = pd.to_numeric(df.get("pi_half_width", pd.Series([0.0] * len(df))), errors="coerce").fillna(0.0)
    if "pi_half_width" not in df.columns and {"interval_lower", "interval_upper"} <= set(df.columns):
        hw = ((pd.to_numeric(df["interval_upper"], errors="coerce") - pd.to_numeric(df["interval_lower"], errors="coerce")) / 2.0).fillna(0.0)

    def _front_and_top(lam: float, sim_thresh: float) -> tuple[set[str], set[str]]:
        mask = (df[sim_col] >= sim_thresh) & (df["mol_weight"] >= obj_v3.preferred_mw_range[0]) & (df["mol_weight"] <= obj_v3.preferred_mw_range[1])
        f1 = -(df[pred_col] - lam * hw)
        f2 = (df["mol_weight"] - obj_v3.preferred_mw_target).abs() / 400.0
        f3 = df[sim_col] - 1.0
        objs = np.column_stack([f1.to_numpy(), f2.to_numpy(), f3.to_numpy()])
        nd = reference_pareto_indices(objs, feasible_mask=mask.to_numpy())
        front_smiles = {str(df.iloc[i]["canonical_smiles"]) for i in nd}
        sub = df[mask].copy()
        sub["_score"] = f1[mask]
        top_smiles = set(sub.sort_values("_score").head(12)["canonical_smiles"].astype(str).tolist())
        return front_smiles, top_smiles

    base_front, base_top = _front_and_top(obj_v3.penalty_lambda, float(pol_cfg["applicability"]["supported_similarity"]))
    perturbations = [
        ("baseline", obj_v3.penalty_lambda, float(pol_cfg["applicability"]["supported_similarity"])),
        ("lambda_0.00", 0.00, float(pol_cfg["applicability"]["supported_similarity"])),
        ("lambda_0.50", 0.50, float(pol_cfg["applicability"]["supported_similarity"])),
        ("sim_0.25", obj_v3.penalty_lambda, 0.25),
        ("sim_0.35", obj_v3.penalty_lambda, 0.35),
    ]
    rows = []
    for name, lam, st in perturbations:
        fr, tp = _front_and_top(lam, st)
        rows.append(
            {
                "perturbation": name,
                "lambda": lam,
                "similarity_threshold": st,
                "front_size": len(fr),
                "front_jaccard_vs_base": _jaccard(base_front, fr),
                "top12_jaccard_vs_base": _jaccard(base_top, tp),
            }
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_dir / "sensitivity_study.csv", pd.DataFrame(rows).to_csv(index=False))
    atomic_write_json(out_dir / "sensitivity_summary.json", {"perturbations": rows})
    logger.info("Sensitivity study saved to %s", out_dir / "sensitivity_study.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
