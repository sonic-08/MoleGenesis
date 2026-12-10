"""Run uncertainty-aware Pareto molecular discovery under a fixed budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import RunManifest, atomic_write_json, atomic_write_text, resolve_run_dir
from molgenesis.config import config_hash, load_config
from molgenesis.runtime import configure_logging, resolve_device, set_seed
from molgenesis.search import run_discovery_method
from molgenesis.uncertainty import ConformalCalibrator
from molgenesis.vae import load_vae_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Pareto molecular discovery.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    parser.add_argument("--method", type=str, default="nsga2_uncertainty", help="Discovery method.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    seed = int(cfg["seed"])
    set_seed(seed)
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    run_dir = resolve_run_dir(args.workdir)
    logger = configure_logging(run_dir / "logs" / "discover.log")
    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=config_hash(cfg), seed=seed, device=str(device)
    )

    primary_task = cfg["data"]["primary_task"]
    manifest.start_stage("discover", inputs={"primary_task": primary_task, "method": args.method})

    try:
        split_df = pd.read_csv(Path(args.workdir) / "splits" / f"{primary_task}.csv")
        train_smiles = split_df[split_df["split"] == "train"]["canonical_smiles"].astype(str).tolist()
        known_smiles = set(split_df["canonical_smiles"].astype(str).tolist())

        gen_df = pd.read_csv(Path(args.workdir) / "data" / "processed" / "generator.csv")
        library_smiles = gen_df["canonical_smiles"].astype(str).tolist()
        known_smiles.update(library_smiles)

        ckpt_paths = sorted((run_dir / "checkpoints" / primary_task / "gnn").glob("*/best.pt"))
        if not ckpt_paths:
            raise FileNotFoundError(f"No GNN checkpoints found for {primary_task}")

        cal_path = run_dir / "calibration" / f"{primary_task}_calibration.json"
        if not cal_path.exists():
            raise FileNotFoundError(f"Calibration file not found: {cal_path}")
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        calibrator = ConformalCalibrator.from_dict(cal_data["calibrator"])

        vae_ckpt = run_dir / "checkpoints" / "generator" / "vae" / str(seed) / "best.pt"
        if not vae_ckpt.exists():
            vae_ckpts = sorted((run_dir / "checkpoints" / "generator" / "vae").glob("*/best.pt"))
            if not vae_ckpts:
                raise FileNotFoundError("No VAE checkpoint found.")
            vae_ckpt = vae_ckpts[0]
        vae, tokenizer, _ = load_vae_model(vae_ckpt, device=device)

        res = run_discovery_method(
            method_name=args.method,
            vae=vae,
            tokenizer=tokenizer,
            gnn_checkpoints=ckpt_paths,
            calibrator=calibrator,
            train_smiles=train_smiles,
            library_smiles=library_smiles,
            known_smiles=known_smiles,
            cfg=cfg,
            device=device,
            seed=seed,
        )

        disc_dir = run_dir / "discovery"
        cand_path = disc_dir / "candidates.csv"
        summary_path = disc_dir / "discovery_summary.json"
        audit_path = disc_dir / "audit.jsonl"

        atomic_write_text(cand_path, res["candidates_df"].to_csv(index=False))
        atomic_write_json(summary_path, res["summary"])
        audit_lines = "\n".join(json.dumps(r) for r in res["audit_log"]) + ("\n" if res["audit_log"] else "")
        atomic_write_text(audit_path, audit_lines)

        logger.info(
            "Discovery (%s) complete | attempted=%d | accepted=%d | pareto=%d",
            args.method,
            res["summary"]["attempted_evals"],
            res["summary"]["unique_accepted"],
            res["summary"]["pareto_count"],
        )
        manifest.complete_stage(
            "discover",
            outputs={"candidates": cand_path, "summary": summary_path, "audit": audit_path},
        )
        return 0
    except Exception as exc:
        manifest.fail_stage("discover", str(exc))
        logger.exception("Discovery failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
