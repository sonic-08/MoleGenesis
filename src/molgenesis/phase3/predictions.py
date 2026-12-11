"""Phase 3-C: Checkpoint-verified predictor reproduction, cluster bootstrap, and paired comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from molgenesis.artifacts import sha256_file
from molgenesis.features import featurize_smiles_list
from molgenesis.gnn import TargetScaler
from molgenesis.graph import smiles_to_graph
from molgenesis.phase2.prediction_metrics import Phase2GNN, _compute_desc_matrix, predict_phase2_gnn


def scaffold_cluster_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scaffold_ids: list[str],
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap MAE and RMSE by resampling Murcko scaffold clusters."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = len(yt)
    if n == 0:
        return {"n": 0, "clusters": 0, "mae": None, "rmse": None, "r2": None}

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if n >= 2 and np.std(yt) > 1e-12 else None

    clusters: dict[str, list[int]] = {}
    for i, sc in enumerate(scaffold_ids):
        clusters.setdefault(str(sc), []).append(i)
    cluster_keys = list(clusters.keys())
    n_clusters = len(cluster_keys)

    out: dict[str, Any] = {
        "n": n,
        "effective_clusters": n_clusters,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "median_abs_error": float(np.median(np.abs(yt - yp))),
    }
    if n_clusters >= 5 and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        maes, rmses = [], []
        for _ in range(n_bootstrap):
            sampled = rng.integers(0, n_clusters, size=n_clusters)
            idx = [i for c_i in sampled for i in clusters[cluster_keys[int(c_i)]]]
            maes.append(mean_absolute_error(yt[idx], yp[idx]))
            rmses.append(np.sqrt(mean_squared_error(yt[idx], yp[idx])))
        out["mae_cluster_ci95"] = [float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))]
        out["rmse_cluster_ci95"] = [float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5))]
    return out


def check_smiles_order_invariance(
    gnn_model: Phase2GNN,
    target_scaler: TargetScaler,
    desc_scaler: Any,
    smiles: str,
    device: torch.device,
) -> float:
    """Verify atom-order permutation consistency using random SMILES renumbering."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return float("nan")
    can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    alt = Chem.MolToSmiles(mol, isomericSmiles=True, doRandom=True)
    g1, g2 = smiles_to_graph(can), smiles_to_graph(alt)
    d1 = desc_scaler.transform(_compute_desc_matrix([can])).astype(np.float32)
    d2 = desc_scaler.transform(_compute_desc_matrix([alt])).astype(np.float32)
    p1 = predict_phase2_gnn(gnn_model, target_scaler, [g1], d1, device)[0]
    p2 = predict_phase2_gnn(gnn_model, target_scaler, [g2], d2, device)[0]
    return float(abs(p1 - p2))


def reproduce_task_predictions(
    task: str,
    split_csv: Path,
    ckpt_root: Path,
    base_cfg: dict[str, Any],
    device: torch.device,
    identity_policy_version: str = "3.0.0",
) -> dict[str, Any]:
    """Load saved Phase 2 checkpoints without altering weights and generate per-molecule test predictions."""
    class_p = ckpt_root / task / "phase2_classical" / "classical_bundle.joblib"
    gnn_dir = ckpt_root / task / "phase2_gnn"
    gnn_ckpts = sorted(gnn_dir.glob("member_*.pt")) if gnn_dir.exists() else []

    if not class_p.exists() or not gnn_ckpts or not split_csv.exists():
        return {
            "task": task,
            "status": "MISSING_INPUT",
            "missing": [
                str(p)
                for p, ok in [(split_csv, split_csv.exists()), (class_p, class_p.exists()), (gnn_dir, bool(gnn_ckpts))]
                if not ok
            ],
        }

    df = pd.read_csv(split_csv)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    val_cal_df = df[(df["split"] == "val") & (df["val_role"] == "val_cal")].reset_index(drop=True)
    if val_cal_df.empty:
        val_cal_df = df[df["split"] == "val"].reset_index(drop=True)
    te_smiles = test_df["canonical_smiles"].astype(str).tolist()
    te_scaffolds = test_df["scaffold_id"].astype(str).tolist()
    y_true = test_df["target"].to_numpy(dtype=np.float64)
    unit = str(test_df["unit"].iloc[0]) if "unit" in test_df.columns and not test_df.empty else ""

    bundle = joblib.load(class_p)
    radius = int(base_cfg["features"]["morgan_radius"])
    nbits = int(base_cfg["features"]["morgan_nbits"])
    fp_te, desc_te, _ = featurize_smiles_list(te_smiles, morgan_radius=radius, morgan_nbits=nbits)
    desc_te_s = bundle["desc_scaler"].transform(desc_te).astype(np.float32)
    X_te = np.hstack([fp_te, desc_te_s]).astype(np.float32)

    preds_by_model: dict[str, np.ndarray] = {
        "ridge": bundle["models"]["ridge"].predict(X_te),
        "random_forest": bundle["models"]["random_forest"].predict(X_te),
    }

    graphs = [smiles_to_graph(s) for s in te_smiles]
    gnn_member_preds = []
    gnn_cal_preds = []
    gnn_hashes = []
    invariance_diff = 0.0

    cal_smiles = val_cal_df["canonical_smiles"].astype(str).tolist() if not val_cal_df.empty else []
    cal_graphs = [smiles_to_graph(s) for s in cal_smiles] if cal_smiles else []
    if cal_smiles:
        _, desc_cal, _ = featurize_smiles_list(cal_smiles, morgan_radius=radius, morgan_nbits=nbits)
        desc_cal_s = bundle["desc_scaler"].transform(desc_cal).astype(np.float32)
    else:
        desc_cal_s = np.zeros((0, 10), dtype=np.float32)

    for cp in gnn_ckpts:
        gnn_hashes.append(sha256_file(cp)[:16])
        ckpt = torch.load(cp, map_location=device, weights_only=False)
        mdl = Phase2GNN(**ckpt["arch"]).to(device)
        mdl.load_state_dict(ckpt["model_state_dict"])
        mdl.eval()
        sc = TargetScaler.from_state_dict(ckpt["target_scaler"])
        gnn_member_preds.append(predict_phase2_gnn(mdl, sc, graphs, desc_te_s, device))
        if cal_graphs:
            gnn_cal_preds.append(predict_phase2_gnn(mdl, sc, cal_graphs, desc_cal_s, device))
        if te_smiles:
            invariance_diff = max(invariance_diff, check_smiles_order_invariance(mdl, sc, bundle["desc_scaler"], te_smiles[0], device))

    preds_by_model["phase2_gnn_ensemble"] = np.mean(np.stack(gnn_member_preds, axis=0), axis=0)
    gnn_std = np.std(np.stack(gnn_member_preds, axis=0), axis=0, ddof=0) if len(gnn_member_preds) > 1 else np.zeros_like(y_true)

    val_cal_rows = []
    if cal_smiles and gnn_cal_preds:
        cal_mean = np.mean(np.stack(gnn_cal_preds, axis=0), axis=0)
        cal_std = np.std(np.stack(gnn_cal_preds, axis=0), axis=0, ddof=0) if len(gnn_cal_preds) > 1 else np.zeros(len(cal_smiles))
        for i in range(len(cal_smiles)):
            val_cal_rows.append(
                {
                    "canonical_smiles": cal_smiles[i],
                    "scaffold_id": str(val_cal_df["scaffold_id"].iloc[i]),
                    "y_true": float(val_cal_df["target"].iloc[i]),
                    "y_pred": float(cal_mean[i]),
                    "pred_std": float(cal_std[i]),
                }
            )

    # Build per-molecule table
    rows = []
    for i in range(len(test_df)):
        for mname, arr in preds_by_model.items():
            err = float(arr[i] - y_true[i])
            rows.append(
                {
                    "prediction_id": f"{task}_{mname}_{i:04d}",
                    "task": task,
                    "model": mname,
                    "canonical_smiles": te_smiles[i],
                    "scaffold_id": te_scaffolds[i],
                    "split_id": "test",
                    "y_true": float(y_true[i]),
                    "y_pred": float(arr[i]),
                    "error": err,
                    "abs_error": abs(err),
                    "pred_std": float(gnn_std[i]) if mname == "phase2_gnn_ensemble" else 0.0,
                    "unit": unit,
                    "model_hash": ",".join(gnn_hashes) if mname == "phase2_gnn_ensemble" else sha256_file(class_p)[:16],
                    "seed": int(base_cfg["seed"]),
                    "identity_policy_version": identity_policy_version,
                }
            )

    metrics = {
        mname: scaffold_cluster_bootstrap(y_true, arr, te_scaffolds, seed=int(base_cfg["seed"]))
        for mname, arr in preds_by_model.items()
    }
    paired_vs_rf = float(
        np.mean(np.abs(y_true - preds_by_model["phase2_gnn_ensemble"]) - np.abs(y_true - preds_by_model["random_forest"]))
    )
    return {
        "task": task,
        "status": "REPRODUCED",
        "unit": unit,
        "metrics": metrics,
        "paired_gnn_minus_rf_mae": paired_vs_rf,
        "smiles_order_max_diff": invariance_diff,
        "predictions_df": pd.DataFrame(rows),
        "val_cal_df": pd.DataFrame(val_cal_rows),
    }
