"""Benchmarking and hypervolume evaluation across search methods and seeds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from pymoo.indicators.hv import HV

from molgenesis.search import run_discovery_method
from molgenesis.tokenizer import SelfiesTokenizer
from molgenesis.uncertainty import ConformalCalibrator
from molgenesis.vae import SelfiesVAE

# Fixed reference point in minimization objective space:
# f1 = -sol_score + ood_pen <= 6.0 (solubility >= -6 log10 mol/L)
# f2 = MW / 500.0 <= 1.5 (MW <= 750 Da)
# f3 = max_train_tanimoto - 1.0 <= 0.0
FIXED_HV_REF_POINT = np.array([6.0, 1.5, 0.0], dtype=np.float64)


def compute_hypervolume(pareto_objectives: np.ndarray, ref_point: np.ndarray = FIXED_HV_REF_POINT) -> float:
    """Compute dominated hypervolume for feasible minimization points strictly below ref_point."""
    if pareto_objectives.size == 0:
        return 0.0
    feasible_mask = np.all(pareto_objectives < ref_point, axis=1)
    pts = pareto_objectives[feasible_mask]
    if len(pts) == 0:
        return 0.0
    hv = HV(ref_point=ref_point)
    return float(hv(pts))


def run_benchmark_comparison(
    vae: SelfiesVAE,
    tokenizer: SelfiesTokenizer,
    gnn_checkpoints: list[str | Path],
    calibrator: ConformalCalibrator,
    train_smiles: list[str],
    library_smiles: list[str],
    known_smiles: set[str],
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare search methods + domain ablation across configured seeds under equal budgets."""
    methods = list(cfg["search"].get("benchmark_methods", ["random_latent", "library_screen", "nsga2_blind", "nsga2_uncertainty"]))
    seeds = [int(s) for s in cfg["seeds"]]

    rows: list[dict[str, Any]] = []
    all_pareto_dfs: list[pd.DataFrame] = []

    runs_spec: list[tuple[str, bool]] = [(m, True) for m in methods]
    runs_spec.append(("nsga2_no_domain_filter", False))

    for method_name, use_domain in runs_spec:
        for s in seeds:
            res = run_discovery_method(
                method_name=method_name,
                vae=vae,
                tokenizer=tokenizer,
                gnn_checkpoints=gnn_checkpoints,
                calibrator=calibrator,
                train_smiles=train_smiles,
                library_smiles=library_smiles,
                known_smiles=known_smiles,
                cfg=cfg,
                device=device,
                seed=s,
                apply_domain_filter=use_domain,
            )
            df = res["candidates_df"]
            summary = dict(res["summary"])
            if not df.empty:
                pareto_df = df[df["is_pareto"]].copy()
                pts = pareto_df[["obj_solubility", "obj_size", "obj_novelty"]].to_numpy(dtype=np.float64)
                hv_val = compute_hypervolume(pts)
                summary["hypervolume"] = hv_val
                summary["mean_pareto_solubility"] = float(pareto_df["pred_solubility"].mean())
                summary["mean_pareto_mw"] = float(pareto_df["mol_weight"].mean())
                summary["ood_pareto_fraction"] = float((~pareto_df["in_domain"]).mean())
                all_pareto_dfs.append(pareto_df)
            else:
                summary["hypervolume"] = 0.0
                summary["mean_pareto_solubility"] = None
                summary["mean_pareto_mw"] = None
                summary["ood_pareto_fraction"] = None
            summary["ref_point"] = FIXED_HV_REF_POINT.tolist()
            rows.append(summary)

    summary_df = pd.DataFrame(rows)
    pareto_all_df = pd.concat(all_pareto_dfs, ignore_index=True) if all_pareto_dfs else pd.DataFrame()
    return summary_df, pareto_all_df
