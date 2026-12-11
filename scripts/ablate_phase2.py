"""Phase 9 & 10 CLI: Feature permutation importance, atom occlusion explainability, and ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.inspection import permutation_importance

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.chemistry import DESCRIPTOR_NAMES
from molgenesis.config import load_config
from molgenesis.features import featurize_smiles_list
from molgenesis.gnn import TargetScaler
from molgenesis.graph import MolGraph, collate_mol_graphs, smiles_to_graph
from molgenesis.phase2.benchmark_protocol import run_single_phase2_search
from molgenesis.phase2.domain import ApplicabilityDomainPolicy
from molgenesis.phase2.objective_contract import ObjectiveContract
from molgenesis.phase2.prediction_metrics import Phase2GNN, _compute_desc_matrix, predict_phase2_gnn
from molgenesis.runtime import configure_logging, resolve_device, set_seed
from molgenesis.uncertainty import ConformalCalibrator
from molgenesis.vae import load_vae_model


def _compute_explainability(
    task: str,
    cfg: dict,
    workdir: Path,
    out_dir: Path,
    device: torch.device,
) -> dict:
    """Compute Phase 9 descriptor permutation importance and GNN atom-occlusion sensitivity."""
    split_df = pd.read_csv(workdir / "splits" / f"{task}.csv")
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    te_smiles = test_df["canonical_smiles"].astype(str).tolist()
    y_te = test_df["target"].to_numpy(dtype=np.float64)

    bundle = joblib.load(out_dir / "checkpoints" / task / "phase2_classical" / "classical_bundle.joblib")
    radius = int(cfg["features"]["morgan_radius"])
    nbits = int(cfg["features"]["morgan_nbits"])
    fp_te, desc_te, _ = featurize_smiles_list(te_smiles, morgan_radius=radius, morgan_nbits=nbits)
    desc_te_s = bundle["desc_scaler"].transform(desc_te).astype(np.float32)
    X_te = np.hstack([fp_te, desc_te_s]).astype(np.float32)

    rf_mdl = bundle["models"]["random_forest"]
    perm = permutation_importance(
        rf_mdl, X_te, y_te, n_repeats=5, random_state=int(cfg["seed"]), scoring="neg_mean_absolute_error"
    )
    # Focus report on the 10 named descriptors + aggregated Morgan FP importance
    desc_offset = nbits
    imp_rows = []
    for i, dname in enumerate(DESCRIPTOR_NAMES):
        imp_rows.append(
            {
                "feature": dname,
                "kind": "descriptor",
                "importance_mean_mae_increase": float(perm.importances_mean[desc_offset + i]),
                "importance_std": float(perm.importances_std[desc_offset + i]),
            }
        )
    imp_rows.append(
        {
            "feature": f"morgan_fp_sum_{nbits}bits",
            "kind": "fingerprint_aggregate",
            "importance_mean_mae_increase": float(np.sum(perm.importances_mean[:nbits])),
            "importance_std": float(np.sqrt(np.sum(perm.importances_std[:nbits] ** 2))),
        }
    )
    imp_df = pd.DataFrame(imp_rows).sort_values("importance_mean_mae_increase", ascending=False)
    exp_dir = out_dir / "explainability"
    atomic_write_text(exp_dir / "feature_importance.csv", imp_df.to_csv(index=False))

    # Atom-occlusion sensitivity on up to 3 test molecules using first Phase2GNN member
    sum_p = out_dir / "predictors" / f"{task}_predictor_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    atom_attributions = []
    gnn_ckpts = summary.get("gnn_member_checkpoints", [])
    if gnn_ckpts:
        ckpt = torch.load(gnn_ckpts[0], map_location=device, weights_only=False)
        mdl = Phase2GNN(**ckpt["arch"]).to(device)
        mdl.load_state_dict(ckpt["model_state_dict"])
        sc = TargetScaler.from_state_dict(ckpt["target_scaler"])
        for smi in te_smiles[:3]:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            g = smiles_to_graph(smi)
            ds = bundle["desc_scaler"].transform(_compute_desc_matrix([smi])).astype(np.float32)
            base_pred = float(predict_phase2_gnn(mdl, sc, [g], ds, device, batch_size=1)[0])
            atom_scores = []
            for a_idx in range(g.num_nodes):
                x_occ = g.x.clone()
                x_occ[a_idx] = 0.0
                g_occ = MolGraph(x=x_occ, edge_index=g.edge_index, edge_attr=g.edge_attr, num_nodes=g.num_nodes)
                occ_pred = float(predict_phase2_gnn(mdl, sc, [g_occ], ds, device, batch_size=1)[0])
                atom_scores.append(
                    {
                        "atom_idx": a_idx,
                        "symbol": mol.GetAtomWithIdx(a_idx).GetSymbol(),
                        "delta_pred_when_masked": base_pred - occ_pred,
                    }
                )
            atom_attributions.append({"smiles": smi, "base_pred": base_pred, "atom_attributions": atom_scores})

    atomic_write_json(exp_dir / "atom_attributions.json", atom_attributions)
    return {"top_descriptor": imp_df.iloc[0]["feature"] if not imp_df.empty else None, "atom_examples": len(atom_attributions)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 9 explainability and Phase 10 search ablations.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    args = parser.parse_args()

    cfg = load_config(args.config, device_override=args.device)
    seed = int(cfg["seed"])
    set_seed(seed)
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    out_dir = Path(args.workdir) / "phase2"
    logger = configure_logging(out_dir / "logs" / "ablate_phase2.log")

    primary_task = cfg["data"]["primary_task"]
    sum_p = out_dir / "predictors" / f"{primary_task}_predictor_summary.json"
    cal_p = out_dir / "calibration" / f"{primary_task}_calibration_phase2.json"
    vae_p = out_dir / "checkpoints" / "generator" / "best_phase2_vae.pt"
    if not (sum_p.exists() and cal_p.exists() and vae_p.exists()):
        logger.error("Missing required Phase 2 artifacts in %s", out_dir)
        return 1

    exp_res = _compute_explainability(primary_task, cfg, Path(args.workdir), out_dir, device)
    logger.info("Phase 9 explainability complete: %s", exp_res)

    pred_summary = json.loads(sum_p.read_text(encoding="utf-8"))
    cal_suite = json.loads(cal_p.read_text(encoding="utf-8"))
    cal_entries = [c for c in cal_suite["comparisons"] if abs(c["alpha"] - 0.10) < 1e-6]
    chosen_cal = cal_entries[-1] if cal_entries else cal_suite["comparisons"][0]
    calibrator = ConformalCalibrator.from_dict(chosen_cal["calibrator_state"])
    vae, tokenizer, _ = load_vae_model(vae_p, device=device)

    split_df = pd.read_csv(Path(args.workdir) / "splits" / f"{primary_task}.csv")
    train_smiles = split_df[split_df["split"] == "train"]["canonical_smiles"].astype(str).tolist()
    known_sources = {str(r["canonical_smiles"]): f"{primary_task}_{r['split']}" for _, r in split_df.iterrows()}
    gen_df = pd.read_csv(Path(args.workdir) / "data" / "processed" / "generator.csv")
    library_smiles = gen_df["canonical_smiles"].astype(str).tolist()
    for smi in library_smiles:
        known_sources.setdefault(smi, "moses_generator")

    domain_policy = ApplicabilityDomainPolicy.from_config(train_smiles, cfg)
    contract = ObjectiveContract.from_config(cfg)
    budget = int(cfg["phase2"]["search"]["attempted_budget"])
    seeds = [int(s) for s in cfg["seeds"]]
    pen_weights = cfg["phase2"]["search"].get("ablation_penalty_weights", [0.0, 0.25, 0.5])

    ablation_specs = [
        ("nsga2_greedy_T0.0", "nsga2_uncertainty", True, 0.25, 0.0),
        ("nsga2_no_domain_filter", "nsga2_uncertainty", False, 0.25, 1.0),
    ]
    for w in pen_weights:
        ablation_specs.append((f"nsga2_unc_w{float(w):.2f}", "nsga2_uncertainty", True, float(w), 1.0))

    ablation_rows = []
    for label, method_name, use_dom, w, temp in ablation_specs:
        for s in seeds:
            res = run_single_phase2_search(
                method_name=method_name,
                protocol="A_equal_attempts",
                budget_limit=budget,
                vae=vae,
                tokenizer=tokenizer,
                task=primary_task,
                predictor_summary=pred_summary,
                phase2_dir=out_dir,
                calibrator=calibrator,
                domain_policy=domain_policy,
                contract=contract,
                library_smiles=library_smiles,
                known_smiles_sources=known_sources,
                cfg=cfg,
                device=device,
                seed=s,
                apply_domain_constraint=use_dom,
                penalty_weight_override=w,
                temperature=temp,
            )
            summ = dict(res["summary"])
            summ.pop("hv_trajectory", None)
            summ["ablation_label"] = label
            summ["penalty_weight"] = w
            summ["domain_constraint"] = use_dom
            summ["temperature"] = temp
            ablation_rows.append(summ)

    ab_df = pd.DataFrame(ablation_rows)
    ab_dir = out_dir / "ablations"
    atomic_write_text(ab_dir / "ablation_results_phase2.csv", ab_df.to_csv(index=False))
    agg = (
        ab_df.groupby("ablation_label", as_index=False)
        .agg(
            feasible_hv_mean=("feasible_hypervolume", "mean"),
            feasible_hv_std=("feasible_hypervolume", "std"),
            feasible_count_mean=("feasible_count", "mean"),
            unique_calls_mean=("unique_predictor_calls", "mean"),
        )
        .to_dict(orient="records")
    )
    atomic_write_json(ab_dir / "ablation_summary_phase2.json", agg)
    logger.info("Phase 10 ablations complete (%d runs).", len(ab_df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
