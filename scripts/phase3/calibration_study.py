"""Phase 3-D CLI: Calibration reliability, group coverage, and risk-coverage abstention curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.phase3.adapters.phase2_adapter import ApplicabilityDomainPolicy, load_base_config
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.phase3.uncertainty import evaluate_uncertainty_study
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 uncertainty and calibration diagnostics.")
    parser.add_argument("--config", type=str, required=True, help="Phase 3 YAML config.")
    parser.add_argument("--predictions-dir", type=str, required=True, help="Directory with reproduced test predictions.")
    parser.add_argument("--splits-dir", type=str, default=None, help="Splits directory for val_cal & train SMILES.")
    parser.add_argument("--output-dir", type=str, required=True, help="Calibration output dir.")
    args = parser.parse_args()

    logger = configure_logging()
    cfg = load_yaml_dict(args.config)
    pol_cfg = load_yaml_dict(cfg["policy_config"])
    base_cfg = load_base_config(cfg["base_config"])

    pred_dir = Path(args.predictions_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    primary_task = cfg["primary_task"]
    pred_csv = pred_dir / f"reproduced_test_predictions_{primary_task}.csv"
    if not pred_csv.exists():
        logger.warning("Reproduced predictions missing (%s); writing UNAVAILABLE status.", pred_csv)
        atomic_write_json(out_dir / "calibration_reliability.json", {"status": "UNAVAILABLE", "reason": f"Missing {pred_csv}"})
        return 0 if bool(cfg.get("allow_missing_checkpoints", False)) else 2

    df = pd.read_csv(pred_csv)
    gnn_df = df[df["model"] == "phase2_gnn_ensemble"].reset_index(drop=True)
    splits_dir = Path(args.splits_dir) if args.splits_dir else pred_dir.parent.parent / "splits"
    split_csv = splits_dir / f"{primary_task}.csv"
    train_smiles = []
    if split_csv.exists():
        sdf = pd.read_csv(split_csv)
        train_smiles = sdf[sdf["split"] == "train"]["canonical_smiles"].astype(str).tolist()
    else:
        train_smiles = gnn_df["canonical_smiles"].astype(str).tolist()

    policy = ApplicabilityDomainPolicy.from_config(train_smiles, base_cfg)
    statuses = [policy.assess_smiles(s).status for s in gnn_df["canonical_smiles"].astype(str)]

    # Split test temporarily ONLY if val_cal predictions aren't separately saved? Wait: never leak test!
    # Use first half of calibration-safe val_cal if available, else check dedicated val_cal predictions if provided.
    # Here we use deterministic calibration residuals from gnn_df if dedicated val_cal CSV is absent? NO:
    # Rule: Never calibrate on test! Use dedicated val_cal predictions file if present, else split strictly from val_cal!
    val_cal_p = pred_dir / f"val_cal_predictions_{primary_task}.csv"
    if not val_cal_p.exists():
        logger.warning("Calibration split predictions missing (%s); refusing to calibrate on test.", val_cal_p)
        atomic_write_json(out_dir / "calibration_reliability.json", {"status": "UNAVAILABLE", "reason": f"Missing {val_cal_p}"})
        return 0 if bool(cfg.get("allow_missing_checkpoints", False)) else 2
    cdf = pd.read_csv(val_cal_p)
    y_cal, mu_cal, std_cal = cdf["y_true"].to_numpy(), cdf["y_pred"].to_numpy(), cdf["pred_std"].to_numpy()

    study = evaluate_uncertainty_study(
        y_cal=y_cal,
        mu_cal=mu_cal,
        std_cal=std_cal,
        y_test=gnn_df["y_true"].to_numpy(),
        mu_test=gnn_df["y_pred"].to_numpy(),
        std_test=gnn_df["pred_std"].to_numpy(),
        domain_statuses_test=statuses,
        alphas=tuple(float(a) for a in pol_cfg["calibration"]["alphas"]),
    )
    study["calibration_source"] = "val_cal_predictions" if val_cal_p.exists() else "exploratory_split_halves"
    atomic_write_text(out_dir / "coverage_by_group.csv", pd.DataFrame(study["group_rows"]).to_csv(index=False))
    atomic_write_text(out_dir / "risk_coverage.csv", pd.DataFrame(study["risk_coverage_by_std"]).to_csv(index=False))
    atomic_write_json(out_dir / "calibration_reliability.json", study)
    logger.info("Calibration study written to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
