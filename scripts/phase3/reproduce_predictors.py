"""Phase 3-C CLI: Reproduce predictor test metrics from saved checkpoints (or report MISSING_INPUT)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.config import load_config
from molgenesis.phase3.predictions import reproduce_task_predictions
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.runtime import configure_logging, resolve_device, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce Phase 2 predictor metrics from checkpoints.")
    parser.add_argument("--config", type=str, required=True, help="Phase 3 YAML config.")
    parser.add_argument("--checkpoint-dir", type=str, required=True, help="Phase 2 checkpoint root dir.")
    parser.add_argument("--splits-dir", type=str, default=None, help="Splits directory (defaults to checkpoint-dir parent/../splits).")
    parser.add_argument("--output-dir", type=str, required=True, help="Phase 3 predictions output dir.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    logger = configure_logging()
    cfg = load_yaml_dict(args.config)
    base_cfg = load_config(cfg["base_config"], seed_override=int(cfg["seed"]), device_override=args.device)
    set_seed(int(cfg["seed"]))
    device = resolve_device(args.device, allow_fallback=True)

    ckpt_root = Path(args.checkpoint_dir)
    splits_dir = Path(args.splits_dir) if args.splits_dir else ckpt_root.parent / "splits"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_preds = []
    comp_rows = []
    missing_any = False

    for task in cfg["tasks"]:
        res = reproduce_task_predictions(
            task=task,
            split_csv=splits_dir / f"{task}.csv",
            ckpt_root=ckpt_root,
            base_cfg=base_cfg,
            device=device,
        )
        if res["status"] != "REPRODUCED":
            missing_any = True
            comp_rows.append({"task": task, "status": "REPORTED_ONLY", "missing": ";".join(res.get("missing", []))})
            logger.warning("Missing inputs for task '%s': %s", task, res.get("missing"))
            continue

        pred_df = res["predictions_df"]
        all_preds.append(pred_df)
        atomic_write_text(out_dir / f"reproduced_test_predictions_{task}.csv", pred_df.to_csv(index=False))
        if not res["val_cal_df"].empty:
            atomic_write_text(out_dir / f"val_cal_predictions_{task}.csv", res["val_cal_df"].to_csv(index=False))
        for mname, mvals in res["metrics"].items():
            comp_rows.append(
                {
                    "task": task,
                    "model": mname,
                    "unit": res["unit"],
                    "status": "REPRODUCED",
                    "n": mvals["n"],
                    "effective_clusters": mvals["effective_clusters"],
                    "mae": mvals["mae"],
                    "rmse": mvals["rmse"],
                    "r2": mvals["r2"],
                    "mae_ci95_lo": mvals.get("mae_cluster_ci95", [None, None])[0],
                    "mae_ci95_hi": mvals.get("mae_cluster_ci95", [None, None])[1],
                    "smiles_order_max_diff": res["smiles_order_max_diff"],
                }
            )

    atomic_write_text(out_dir / "paired_model_comparison.csv", pd.DataFrame(comp_rows).to_csv(index=False))
    atomic_write_json(out_dir / "reproduction_status.json", {"missing_any": missing_any, "rows": comp_rows})
    if missing_any and not bool(cfg.get("allow_missing_checkpoints", False)):
        logger.error("Missing checkpoints/splits for reproduction; exiting nonzero per Phase 3 contract.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
