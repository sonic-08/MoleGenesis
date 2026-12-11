"""Phase 5 CLI: Multi-alpha calibration comparison and 3-state applicability domain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from molgenesis.artifacts import atomic_write_json
from molgenesis.config import load_config
from molgenesis.features import featurize_smiles_list
from molgenesis.graph import smiles_to_graph
from molgenesis.phase2.calibration import evaluate_calibration_suite
from molgenesis.phase2.domain import ApplicabilityDomainPolicy
from molgenesis.phase2.prediction_metrics import Phase2GNN, _compute_desc_matrix, predict_phase2_gnn
from molgenesis.gnn import TargetScaler
from molgenesis.runtime import configure_logging, resolve_device, set_seed


def _predict_with_task_models(
    task: str,
    df_subset: pd.DataFrame,
    summary: dict,
    out_dir: Path,
    cfg: dict,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (champion_mean, gnn_std_or_zeros) on df_subset."""
    smiles = df_subset["canonical_smiles"].astype(str).tolist()
    champ = summary["champion_model"]

    # Always compute GNN ensemble spread if checkpoints exist
    gnn_ckpts = summary.get("gnn_member_checkpoints", [])
    gnn_preds = []
    if gnn_ckpts:
        class_bundle = joblib.load(out_dir / "checkpoints" / task / "phase2_classical" / "classical_bundle.joblib")
        desc_s = class_bundle["desc_scaler"].transform(_compute_desc_matrix(smiles)).astype(np.float32)
        graphs = [smiles_to_graph(s) for s in smiles]
        for cp in gnn_ckpts:
            ckpt = torch.load(cp, map_location=device, weights_only=False)
            mdl = Phase2GNN(**ckpt["arch"]).to(device)
            mdl.load_state_dict(ckpt["model_state_dict"])
            sc = TargetScaler.from_state_dict(ckpt["target_scaler"])
            gnn_preds.append(predict_phase2_gnn(mdl, sc, graphs, desc_s, device))

    gnn_std = np.std(np.stack(gnn_preds, axis=0), axis=0, ddof=0) if len(gnn_preds) > 1 else np.zeros(len(smiles))

    if champ == "phase2_gnn_ensemble" and gnn_preds:
        mean_pred = np.mean(np.stack(gnn_preds, axis=0), axis=0)
    else:
        class_bundle = joblib.load(out_dir / "checkpoints" / task / "phase2_classical" / "classical_bundle.joblib")
        radius = int(cfg["features"]["morgan_radius"])
        nbits = int(cfg["features"]["morgan_nbits"])
        fp, desc, _ = featurize_smiles_list(smiles, morgan_radius=radius, morgan_nbits=nbits)
        X = np.hstack([fp, class_bundle["desc_scaler"].transform(desc)]).astype(np.float32)
        mean_pred = class_bundle["models"][champ].predict(X)

    return mean_pred, gnn_std


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 calibration & domain stratification.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    args = parser.parse_args()

    cfg = load_config(args.config, device_override=args.device)
    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    out_dir = Path(args.workdir) / "phase2"
    logger = configure_logging(out_dir / "logs" / "calibrate_phase2.log")

    cal_cfg = cfg["phase2"]["calibration"]
    alphas = [float(a) for a in cal_cfg["alphas"]]
    spread_floor = float(cfg["uncertainty"].get("spread_floor", 0.05))

    for task in cfg["data"]["tasks"]:
        sum_p = out_dir / "predictors" / f"{task}_predictor_summary.json"
        if not sum_p.exists():
            logger.error("Predictor summary missing for task '%s': %s", task, sum_p)
            return 1
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        df = pd.read_csv(Path(args.workdir) / "splits" / f"{task}.csv")

        train_df = df[df["split"] == "train"].reset_index(drop=True)
        cal_df = df[(df["split"] == "val") & (df["val_role"] == "val_cal")].reset_index(drop=True)
        if cal_df.empty:
            cal_df = df[df["split"] == "val"].reset_index(drop=True)
        test_df = df[df["split"] == "test"].reset_index(drop=True)

        mu_cal, std_cal = _predict_with_task_models(task, cal_df, summary, out_dir, cfg, device)
        mu_te, std_te = _predict_with_task_models(task, test_df, summary, out_dir, cfg, device)

        policy = ApplicabilityDomainPolicy.from_config(train_df["canonical_smiles"].astype(str).tolist(), cfg)
        te_assessments = policy.assess_batch(test_df["canonical_smiles"].astype(str).tolist())
        te_statuses = [a.status for a in te_assessments]

        suite = evaluate_calibration_suite(
            y_cal=cal_df["target"].to_numpy(dtype=np.float64),
            mu_cal=mu_cal,
            std_cal=std_cal,
            y_test=test_df["target"].to_numpy(dtype=np.float64),
            mu_test=mu_te,
            std_test=std_te,
            domain_statuses_test=te_statuses,
            alphas=alphas,
            spread_floor=spread_floor,
        )
        suite["task"] = task
        suite["champion_model"] = summary["champion_model"]
        atomic_write_json(out_dir / "calibration" / f"{task}_calibration_phase2.json", suite)
        logger.info("Task=%s | Calibration comparisons saved (%d entries)", task, len(suite["comparisons"]))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
