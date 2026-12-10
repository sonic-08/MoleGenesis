"""Train and evaluate baseline property prediction models."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import RunManifest, atomic_write_json, atomic_write_text, resolve_run_dir
from molgenesis.baseline import train_and_evaluate_baselines
from molgenesis.config import config_hash, load_config, save_resolved_config
from molgenesis.runtime import configure_logging, get_environment_snapshot, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train baseline property predictors.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--task", type=str, default=None, help="Optional single task override.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed)
    seed = int(cfg["seed"])
    set_seed(seed)

    run_dir = resolve_run_dir(args.workdir)
    logger = configure_logging(run_dir / "logs" / "train_baseline.log")
    save_resolved_config(cfg, run_dir / "config.resolved.yaml")
    env = get_environment_snapshot(args.workdir)
    atomic_write_json(run_dir / "environment.json", env)

    manifest = RunManifest.load_or_create(
        run_dir,
        config_hash_val=config_hash(cfg),
        seed=seed,
        device="cpu",
        git_revision=env["git"]["commit"],
    )

    tasks = [args.task] if args.task else list(cfg["data"]["tasks"])
    manifest.start_stage("train_baseline", inputs={"tasks": tasks})
    outputs: dict[str, Path] = {}

    try:
        for task in tasks:
            split_path = Path(args.workdir) / "splits" / f"{task}.csv"
            if not split_path.exists():
                raise FileNotFoundError(f"Split file not found for task '{task}': {split_path}")
            df = pd.read_csv(split_path)

            ckpt_dir = run_dir / "checkpoints" / task / "baseline" / str(seed)
            res = train_and_evaluate_baselines(df, cfg, ckpt_dir)

            metrics_path = run_dir / "metrics" / task / "baseline" / f"{seed}.json"
            atomic_write_json(metrics_path, res["metrics"])

            pred_path = run_dir / "predictions" / f"{task}_baseline_test.csv"
            atomic_write_text(pred_path, res["predictions_df"].to_csv(index=False))

            outputs[f"{task}_metrics"] = metrics_path
            outputs[f"{task}_predictions"] = pred_path
            outputs[f"{task}_bundle"] = Path(res["bundle_path"])

            rf_test = res["metrics"]["models"]["random_forest"]["test"]
            logger.info(
                "Task=%s | RF test MAE=%.4f RMSE=%.4f R2=%s",
                task,
                rf_test["mae"],
                rf_test["rmse"],
                f"{rf_test['r2']:.4f}" if rf_test["r2"] is not None else "N/A",
            )

        manifest.complete_stage("train_baseline", outputs=outputs)
        logger.info("Baseline training complete. Outputs under %s", run_dir)
        return 0
    except Exception as exc:
        manifest.fail_stage("train_baseline", str(exc))
        logger.exception("Baseline training failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
