"""Phase 4 CLI: Diagnose generator mode collapse and compare greedy vs stochastic vs AR LM."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.config import load_config
from molgenesis.phase2.generator_metrics import diagnose_and_benchmark_generators
from molgenesis.runtime import configure_logging, resolve_device, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose and benchmark Phase 2 generators.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    out_dir = Path(args.workdir) / "phase2"
    logger = configure_logging(out_dir / "logs" / "diagnose_generator_phase2.log")

    vae_ckpt = out_dir / "checkpoints" / "generator" / "best_phase2_vae.pt"
    if not vae_ckpt.exists():
        logger.error("Phase 2 VAE checkpoint missing: %s", vae_ckpt)
        return 1

    ar_ckpt = out_dir / "checkpoints" / "generator" / "best_ar_lm.pt"
    gen_df = pd.read_csv(Path(args.workdir) / "data" / "processed" / "generator.csv")
    train_smiles = gen_df["canonical_smiles"].astype(str).tolist()

    primary_task = cfg["data"]["primary_task"]
    split_df = pd.read_csv(Path(args.workdir) / "splits" / f"{primary_task}.csv")
    labeled_train = split_df[split_df["split"] == "train"]["canonical_smiles"].astype(str).tolist()

    res = diagnose_and_benchmark_generators(
        vae_ckpt=vae_ckpt,
        ar_ckpt=ar_ckpt if ar_ckpt.exists() else None,
        train_smiles=train_smiles,
        labeled_train_smiles=labeled_train,
        cfg=cfg,
        device=device,
    )
    atomic_write_json(out_dir / "generator" / "generator_diagnosis.json", res)
    df_bench = pd.DataFrame(res["benchmarks"])
    atomic_write_text(out_dir / "generator" / "generator_benchmark.csv", df_bench.to_csv(index=False))

    agg = df_bench.groupby("method", as_index=False)[["valid_rate", "unique_fraction_of_samples", "unique_scaffolds", "internal_diversity"]].mean()
    logger.info("Generator diagnosis complete. Mean metrics by method:\n%s", agg.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
