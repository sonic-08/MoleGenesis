"""Phase 3 CLI: Diagnose, tune, and select validation-champion property predictors."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.config import load_config
from molgenesis.phase2.prediction_metrics import run_gnn_debug_checks, tune_and_evaluate_task_phase2
from molgenesis.runtime import configure_logging, resolve_device, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune Phase 2 property predictors and select champion.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    parser.add_argument("--task", type=str, default=None, help="Optional single task.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    out_dir = Path(args.workdir) / "phase2"
    logger = configure_logging(out_dir / "logs" / "tune_predictors_phase2.log")

    debug_res = run_gnn_debug_checks(device=device)
    atomic_write_json(out_dir / "predictors" / "gnn_debug_checks.json", debug_res)
    if not debug_res["passed"]:
        logger.error("Phase 2 GNN debug checks FAILED: %s", debug_res)
        return 1
    logger.info("Phase 2 GNN debug checks PASSED.")

    tasks = [args.task] if args.task else list(cfg["data"]["tasks"])
    table_rows = []
    for task in tasks:
        split_p = Path(args.workdir) / "splits" / f"{task}.csv"
        if not split_p.exists():
            logger.error("Split CSV not found for task '%s': %s", task, split_p)
            return 1
        df = pd.read_csv(split_p)
        res = tune_and_evaluate_task_phase2(task, df, cfg, out_dir, device)
        champ = res["champion_model"]
        for mname, mvals in res["test_metrics"].items():
            table_rows.append(
                {
                    "task": task,
                    "unit": res["unit"],
                    "model": mname,
                    "is_champion": mname == champ,
                    "n": mvals["n"],
                    "mae": mvals["mae"],
                    "rmse": mvals["rmse"],
                    "r2": mvals["r2"],
                }
            )
        logger.info(
            "Task=%s | Champion=%s | Test MAE=%.4f | Test RMSE=%.4f",
            task,
            champ,
            res["test_metrics"][champ]["mae"],
            res["test_metrics"][champ]["rmse"],
        )

    atomic_write_text(out_dir / "predictors" / "predictor_comparison.csv", pd.DataFrame(table_rows).to_csv(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
