"""Phase 4 CLI: Train tuned Phase 2 SELFIES VAE (with KL free-bits & word dropout) and AR baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_json, sha256_file
from molgenesis.config import config_hash, load_config
from molgenesis.phase2.generator_metrics import train_autoregressive_baseline, train_phase2_vae
from molgenesis.runtime import configure_logging, resolve_device, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Phase 2 SELFIES VAE and AR baseline.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    out_dir = Path(args.workdir) / "phase2"
    logger = configure_logging(out_dir / "logs" / "train_generator_phase2.log")

    gen_p = Path(args.workdir) / "data" / "processed" / "generator.csv"
    if not gen_p.exists():
        logger.error("Generator corpus not found: %s", gen_p)
        return 1

    gen_df = pd.read_csv(gen_p)
    smiles_list = gen_df["canonical_smiles"].astype(str).tolist()

    ckpt_dir = out_dir / "checkpoints" / "generator"
    vae_res = train_phase2_vae(
        smiles_list=smiles_list,
        cfg=cfg,
        ckpt_dir=ckpt_dir,
        device=device,
        cfg_hash=config_hash(cfg),
        data_hash=sha256_file(gen_p),
    )
    atomic_write_json(out_dir / "generator" / "vae_train_history.json", vae_res)
    logger.info("Phase 2 VAE trained -> %s", vae_res["best_path"])

    if bool(cfg["phase2"]["generator"].get("train_autoregressive_baseline", True)):
        ar_path = train_autoregressive_baseline(smiles_list, cfg, ckpt_dir, device)
        logger.info("Phase 2 AR LM baseline trained -> %s", ar_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
