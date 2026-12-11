"""Phase 3 CLI: Summarize and evaluate Phase 2 predictor results against legacy reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_json
from molgenesis.config import load_config
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 predictors vs legacy baseline.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.workdir) / "phase2"
    logger = configure_logging(out_dir / "logs" / "evaluate_predictors_phase2.log")

    comp_p = out_dir / "predictors" / "predictor_comparison.csv"
    if not comp_p.exists():
        logger.error("Predictor comparison CSV missing: %s. Run tune_predictors_phase2.py first.", comp_p)
        return 1

    comp_df = pd.read_csv(comp_p)
    legacy_p = Path(args.workdir) / "phase2_audit" / "phase2_baseline_metrics.json"
    legacy_mae = {}
    if legacy_p.exists():
        leg = json.loads(legacy_p.read_text(encoding="utf-8")).get("reported_only", {})
        legacy_mae = {
            "esol": leg.get("esol_test_mae", {}),
            "freesolv": leg.get("freesolv_test_mae", {}),
            "lipophilicity": leg.get("lipophilicity_test_mae", {}),
        }

    eval_summary = {
        "tasks": {},
        "provenance": "reproduced_from_phase2_source",
    }
    for task, grp in comp_df.groupby("task"):
        champ_row = grp[grp["is_champion"]].iloc[0]
        eval_summary["tasks"][str(task)] = {
            "champion_model": str(champ_row["model"]),
            "champion_test_mae": float(champ_row["mae"]),
            "champion_test_rmse": float(champ_row["rmse"]),
            "champion_test_r2": float(champ_row["r2"]) if pd.notna(champ_row["r2"]) else None,
            "legacy_reported_test_mae": legacy_mae.get(str(task), {}),
        }

    atomic_write_json(out_dir / "predictors" / "predictor_eval_vs_legacy.json", eval_summary)
    logger.info("Predictor evaluation complete: %s", out_dir / "predictors" / "predictor_eval_vs_legacy.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
