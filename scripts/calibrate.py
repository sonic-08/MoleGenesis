"""Calibrate conformal uncertainty intervals and applicability domain on validation data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import RunManifest, atomic_write_json, atomic_write_text, resolve_run_dir
from molgenesis.config import config_hash, load_config
from molgenesis.gnn import predict_gnn_ensemble
from molgenesis.graph import smiles_to_graph
from molgenesis.runtime import configure_logging, resolve_device, set_seed
from molgenesis.uncertainty import (
    ConformalCalibrator,
    compute_domain_similarities,
    evaluate_calibration,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate conformal intervals and applicability domain.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    parser.add_argument("--task", type=str, default=None, help="Optional single task override.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    seed = int(cfg["seed"])
    set_seed(seed)
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    run_dir = resolve_run_dir(args.workdir)
    logger = configure_logging(run_dir / "logs" / "calibrate.log")
    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=config_hash(cfg), seed=seed, device=str(device)
    )

    tasks = [args.task] if args.task else list(cfg["data"]["tasks"])
    unc_cfg = cfg["uncertainty"]
    alpha = float(unc_cfg["alpha"])
    spread_floor = float(unc_cfg.get("spread_floor", 0.05))
    norm_by_spread = bool(unc_cfg.get("normalize_by_spread", True))
    ood_thresh = float(cfg["chemistry"].get("ood_similarity_threshold", 0.30))
    radius = int(cfg["features"]["morgan_radius"])
    nbits = int(cfg["features"]["morgan_nbits"])
    batch_size = int(cfg["gnn"]["batch_size"])

    manifest.start_stage("calibrate", inputs={"tasks": tasks, "alpha": alpha})
    outputs: dict[str, Path] = {}

    try:
        for task in tasks:
            split_path = Path(args.workdir) / "splits" / f"{task}.csv"
            df = pd.read_csv(split_path)
            train_df = df[df["split"] == "train"].reset_index(drop=True)
            cal_df = df[(df["split"] == "val") & (df["val_role"] == "val_cal")].reset_index(drop=True)
            if cal_df.empty:
                cal_df = df[df["split"] == "val"].reset_index(drop=True)
            test_df = df[df["split"] == "test"].reset_index(drop=True)

            ckpt_dir = run_dir / "checkpoints" / task / "gnn"
            ckpt_paths = sorted(ckpt_dir.glob("*/best.pt"))
            if not ckpt_paths:
                raise FileNotFoundError(f"No GNN checkpoints found in {ckpt_dir} for calibration.")

            cal_graphs = [smiles_to_graph(s) for s in cal_df["canonical_smiles"]]
            cal_mean, cal_std = predict_gnn_ensemble(ckpt_paths, cal_graphs, device=device, batch_size=batch_size)
            cal_y = cal_df["target"].to_numpy()

            calibrator = ConformalCalibrator.fit(
                y_cal=cal_y,
                pred_mean=cal_mean,
                pred_std=cal_std,
                alpha=alpha,
                normalize_by_spread=norm_by_spread,
                spread_floor=spread_floor,
            )

            test_graphs = [smiles_to_graph(s) for s in test_df["canonical_smiles"]]
            test_mean, test_std = predict_gnn_ensemble(ckpt_paths, test_graphs, device=device, batch_size=batch_size)
            test_y = test_df["target"].to_numpy()

            lower, upper, half_width = calibrator.predict_interval(test_mean, test_std)
            test_sims = compute_domain_similarities(
                test_df["canonical_smiles"].tolist(),
                train_df["canonical_smiles"].tolist(),
                radius=radius,
                nbits=nbits,
            )
            in_domain = test_sims >= ood_thresh

            eval_metrics = evaluate_calibration(
                y_true=test_y,
                pred_mean=test_mean,
                lower=lower,
                upper=upper,
                half_width=half_width,
                in_domain=in_domain,
                alpha=alpha,
            )

            cal_artifact = {
                "task": task,
                "ood_similarity_threshold": ood_thresh,
                "calibrator": calibrator.to_dict(),
                "test_evaluation": eval_metrics,
                "checkpoints": [str(p) for p in ckpt_paths],
            }
            cal_path = run_dir / "calibration" / f"{task}_calibration.json"
            atomic_write_json(cal_path, cal_artifact)
            outputs[f"{task}_calibration"] = cal_path

            pred_df = test_df[["molecule_id", "canonical_smiles", "scaffold_id", "target", "unit"]].copy()
            pred_df["pred_mean"] = test_mean
            pred_df["pred_std"] = test_std
            pred_df["pi_lower"] = lower
            pred_df["pi_upper"] = upper
            pred_df["pi_half_width"] = half_width
            pred_df["max_train_tanimoto"] = test_sims
            pred_df["in_domain"] = in_domain
            pred_path = run_dir / "predictions" / f"{task}_calibrated_test.csv"
            atomic_write_text(pred_path, pred_df.to_csv(index=False))
            outputs[f"{task}_calibrated_predictions"] = pred_path

            logger.info(
                "Task=%s | Cal available=%s | Nominal=%.2f | Observed=%s | OOD=%d/%d",
                task,
                calibrator.available,
                1.0 - alpha,
                f"{eval_metrics['observed_coverage']:.3f}" if eval_metrics["observed_coverage"] is not None else "N/A",
                int((~in_domain).sum()),
                len(in_domain),
            )

        manifest.complete_stage("calibrate", outputs=outputs)
        return 0
    except Exception as exc:
        manifest.fail_stage("calibrate", str(exc))
        logger.exception("Calibration failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
