"""Evaluate trained SELFIES VAE generation quality and novelty."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import RunManifest, atomic_write_json, resolve_run_dir
from molgenesis.config import config_hash, load_config
from molgenesis.runtime import configure_logging, resolve_device, set_seed
from molgenesis.vae import evaluate_vae_generation, load_vae_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SELFIES VAE.")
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
    logger = configure_logging(run_dir / "logs" / "evaluate_vae.log")
    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=config_hash(cfg), seed=seed, device=str(device)
    )

    gen_path = Path(args.workdir) / "data" / "processed" / "generator.csv"
    ckpt_path = run_dir / "checkpoints" / "generator" / "vae" / str(seed) / "best.pt"
    manifest.start_stage("evaluate_vae", inputs={"checkpoint": str(ckpt_path)})

    try:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"VAE checkpoint not found: {ckpt_path}")
        gen_df = pd.read_csv(gen_path)
        train_smiles = gen_df["canonical_smiles"].astype(str).tolist()
        model, tokenizer, _ = load_vae_model(ckpt_path, device=device)

        eval_res = evaluate_vae_generation(model, tokenizer, train_smiles, cfg, device=device)
        out_path = run_dir / "generation" / "vae_eval.json"
        atomic_write_json(out_path, eval_res)

        vg = eval_res["vae_generation"]
        logger.info(
            "VAE eval (%d samples) | valid=%.2f%% | accepted=%.2f%% | unique=%d | novel=%d",
            vg["n_samples"],
            100.0 * vg["valid_rate"],
            100.0 * vg["domain_accepted_rate"],
            vg["unique_accepted_count"],
            vg["novel_accepted_count"],
        )
        manifest.complete_stage("evaluate_vae", outputs={"vae_eval": out_path})
        return 0
    except Exception as exc:
        manifest.fail_stage("evaluate_vae", str(exc))
        logger.exception("VAE evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
