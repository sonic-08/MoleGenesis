"""Benchmark search methods and ablations using frozen models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import RunManifest, atomic_write_json, atomic_write_text, resolve_run_dir
from molgenesis.config import config_hash, load_config
from molgenesis.evaluation import run_benchmark_comparison
from molgenesis.runtime import configure_logging, resolve_device, set_seed
from molgenesis.uncertainty import ConformalCalibrator
from molgenesis.vae import load_vae_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark search methods and ablations.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    seed = int(cfg["seed"])
    set_seed(seed)
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    run_dir = resolve_run_dir(args.workdir)
    logger = configure_logging(run_dir / "logs" / "benchmark.log")
    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=config_hash(cfg), seed=seed, device=str(device)
    )

    primary_task = cfg["data"]["primary_task"]
    manifest.start_stage("benchmark", inputs={"primary_task": primary_task})

    try:
        split_df = pd.read_csv(Path(args.workdir) / "splits" / f"{primary_task}.csv")
        train_smiles = split_df[split_df["split"] == "train"]["canonical_smiles"].astype(str).tolist()
        known_smiles = set(split_df["canonical_smiles"].astype(str).tolist())

        gen_df = pd.read_csv(Path(args.workdir) / "data" / "processed" / "generator.csv")
        library_smiles = gen_df["canonical_smiles"].astype(str).tolist()
        known_smiles.update(library_smiles)

        ckpt_paths = sorted((run_dir / "checkpoints" / primary_task / "gnn").glob("*/best.pt"))
        cal_data = json.loads((run_dir / "calibration" / f"{primary_task}_calibration.json").read_text(encoding="utf-8"))
        calibrator = ConformalCalibrator.from_dict(cal_data["calibrator"])

        vae_ckpts = sorted((run_dir / "checkpoints" / "generator" / "vae").glob("*/best.pt"))
        if not vae_ckpts:
            raise FileNotFoundError("No VAE checkpoint found for benchmark.")
        vae, tokenizer, _ = load_vae_model(vae_ckpts[0], device=device)

        summary_df, pareto_df = run_benchmark_comparison(
            vae=vae,
            tokenizer=tokenizer,
            gnn_checkpoints=ckpt_paths,
            calibrator=calibrator,
            train_smiles=train_smiles,
            library_smiles=library_smiles,
            known_smiles=known_smiles,
            cfg=cfg,
            device=device,
        )

        bench_dir = run_dir / "benchmark"
        sum_path = bench_dir / "summary.csv"
        par_path = bench_dir / "pareto_all_methods.csv"
        agg_path = bench_dir / "aggregated.json"

        atomic_write_text(sum_path, summary_df.to_csv(index=False))
        atomic_write_text(par_path, pareto_df.to_csv(index=False))

        agg = (
            summary_df.groupby("method", as_index=False)
            .agg(
                hypervolume_mean=("hypervolume", "mean"),
                hypervolume_std=("hypervolume", "std"),
                unique_accepted_mean=("unique_accepted", "mean"),
                pareto_count_mean=("pareto_count", "mean"),
                wall_time_mean=("wall_time_sec", "mean"),
            )
            .to_dict(orient="records")
        )
        atomic_write_json(agg_path, agg)

        logger.info("Benchmark complete. Summary saved to %s", sum_path)
        manifest.complete_stage("benchmark", outputs={"summary": sum_path, "aggregated": agg_path})
        return 0
    except Exception as exc:
        manifest.fail_stage("benchmark", str(exc))
        logger.exception("Benchmark failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
