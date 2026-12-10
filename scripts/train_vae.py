"""Train the SELFIES Variational Autoencoder on the leakage-free generator corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import (
    RunManifest,
    atomic_write_json,
    resolve_run_dir,
    sha256_file,
)
from molgenesis.config import config_hash, load_config, save_resolved_config
from molgenesis.runtime import configure_logging, get_environment_snapshot, resolve_device, set_seed
from molgenesis.vae import train_vae_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Train SELFIES VAE.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if compatible.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    seed = int(cfg["seed"])
    set_seed(seed)
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    run_dir = resolve_run_dir(args.workdir)
    logger = configure_logging(run_dir / "logs" / "train_vae.log")
    save_resolved_config(cfg, run_dir / "config.resolved.yaml")
    env = get_environment_snapshot(args.workdir)

    cfg_h = config_hash(cfg)
    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=cfg_h, seed=seed, device=str(device), git_revision=env["git"]["commit"]
    )

    gen_path = Path(args.workdir) / "data" / "processed" / "generator.csv"
    if not gen_path.exists():
        logger.error("Generator corpus not found: %s", gen_path)
        return 1

    data_h = sha256_file(gen_path)
    manifest.start_stage("train_vae", inputs={"generator_csv": str(gen_path), "data_hash": data_h})

    try:
        gen_df = pd.read_csv(gen_path)
        smiles_list = gen_df["canonical_smiles"].astype(str).tolist()
        ckpt_dir = run_dir / "checkpoints" / "generator" / "vae" / str(seed)
        res = train_vae_model(
            smiles_list=smiles_list,
            cfg=cfg,
            checkpoint_dir=ckpt_dir,
            device=device,
            cfg_hash=cfg_h,
            data_hash=data_h,
            resume=args.resume,
        )

        metrics_path = run_dir / "generation" / "vae_train_history.json"
        atomic_write_json(
            metrics_path,
            {
                "vocab_size": res["vocab_size"],
                "tokenizer_stats": res["tokenizer_stats"],
                "history": res["history"],
            },
        )
        manifest.complete_stage(
            "train_vae",
            outputs={"vae_best": Path(res["best_path"]), "vae_history": metrics_path},
            model_ids=[f"selfies_vae_{seed}"],
        )
        logger.info("VAE training complete. Best checkpoint: %s", res["best_path"])
        return 0
    except Exception as exc:
        manifest.fail_stage("train_vae", str(exc))
        logger.exception("VAE training failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
