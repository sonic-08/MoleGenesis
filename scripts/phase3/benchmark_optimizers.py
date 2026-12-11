"""Phase 3-F CLI: Pre-registered paired-seed optimizer benchmark with resume support."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.phase3.adapters.phase2_adapter import ApplicabilityDomainPolicy, load_base_config, load_vae_model
from molgenesis.phase3.objectives import ObjectivesV3
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.phase3.risk_policy import RiskPolicyV3
from molgenesis.phase3.search_protocols import compute_paired_seed_stats, run_phase3_method
from molgenesis.runtime import configure_logging, resolve_device, set_seed
from molgenesis.uncertainty import ConformalCalibrator


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 paired-seed optimizer benchmark.")
    parser.add_argument("--config", type=str, required=True, help="Path to benchmark_v3.yaml.")
    parser.add_argument("--phase3-config", type=str, default="configs/phase3/smoke.yaml", help="Phase 3 profile config.")
    parser.add_argument("--profile", type=str, default="smoke", choices=["smoke", "standard", "research"])
    parser.add_argument("--phase2-dir", type=str, required=True, help="Directory with Phase 2 checkpoints/artifacts.")
    parser.add_argument("--data-dir", type=str, default=None, help="Workdir with splits/ and data/processed/.")
    parser.add_argument("--output-dir", type=str, required=True, help="Search benchmark output dir.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", action="store_true", help="Resume from per-method checkpoints.")
    args = parser.parse_args()

    logger = configure_logging()
    bench_cfg = load_yaml_dict(args.config)
    p3_cfg = load_yaml_dict(args.phase3_config)
    base_cfg = load_base_config(p3_cfg["base_config"], device_override=args.device)
    obj_cfg = load_yaml_dict(p3_cfg["objective_config"])
    pol_cfg = load_yaml_dict(p3_cfg["policy_config"])
    device = resolve_device(args.device, allow_fallback=True)
    set_seed(int(p3_cfg["seed"]))

    p2_dir = Path(args.phase2_dir)
    data_dir = Path(args.data_dir) if args.data_dir else p2_dir.parent
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    primary_task = p3_cfg["primary_task"]
    sum_p = p2_dir / "predictors" / f"{primary_task}_predictor_summary.json"
    cal_p = p2_dir / "calibration" / f"{primary_task}_calibration_phase2.json"
    vae_p = p2_dir / "checkpoints" / "generator" / "best_phase2_vae.pt"
    if not (sum_p.exists() and cal_p.exists() and vae_p.exists()):
        logger.error("Required Phase 2 predictor/calibrator/VAE missing under %s", p2_dir)
        return 2

    pred_summary = json.loads(sum_p.read_text(encoding="utf-8"))
    cal_suite = json.loads(cal_p.read_text(encoding="utf-8"))
    cal_entries = [c for c in cal_suite["comparisons"] if abs(c["alpha"] - 0.10) < 1e-6]
    calibrator = ConformalCalibrator.from_dict((cal_entries[-1] if cal_entries else cal_suite["comparisons"][0])["calibrator_state"])
    vae, tokenizer, _ = load_vae_model(vae_p, device=device)

    split_df = pd.read_csv(data_dir / "splits" / f"{primary_task}.csv")
    train_smiles = split_df[split_df["split"] == "train"]["canonical_smiles"].astype(str).tolist()
    known_sources = {str(r["canonical_smiles"]): f"{primary_task}_{r['split']}" for _, r in split_df.iterrows()}
    gen_df = pd.read_csv(data_dir / "data" / "processed" / "generator.csv")
    library_smiles = gen_df["canonical_smiles"].astype(str).tolist()
    for smi in library_smiles:
        known_sources.setdefault(smi, "moses_generator")

    dom_policy = ApplicabilityDomainPolicy.from_config(train_smiles, base_cfg)
    obj_v3 = ObjectivesV3(obj_cfg, pol_cfg)
    risk_policy = RiskPolicyV3.from_configs(pol_cfg, obj_cfg)

    prof = bench_cfg["profiles"][args.profile]
    seeds = [int(s) for s in prof["seed_list"]]
    protocols = [
        ("A_equal_attempts", int(prof["attempted_proposals"])),
        ("B_equal_unique", int(prof["unique_predictor_calls"])),
    ]

    summary_rows = []
    all_cands = []
    for proto, limit in protocols:
        for method in bench_cfg["methods"]:
            for s in seeds:
                res = run_phase3_method(
                    method=method,
                    protocol=proto,
                    budget_limit=limit,
                    vae=vae,
                    tokenizer=tokenizer,
                    task=primary_task,
                    predictor_summary=pred_summary,
                    phase2_dir=p2_dir,
                    calibrator=calibrator,
                    domain_policy=dom_policy,
                    obj_v3=obj_v3,
                    risk_policy=risk_policy,
                    library_smiles=library_smiles,
                    known_sources=known_sources,
                    base_cfg=base_cfg,
                    device=device,
                    seed=s,
                    ckpt_dir=ckpt_dir,
                    resume=args.resume,
                )
                summary_rows.append(res["summary"])
                if not res["candidates_df"].empty:
                    all_cands.append(res["candidates_df"])

    sum_df = pd.DataFrame(summary_rows)
    stats_df = compute_paired_seed_stats(sum_df, primary_metric="supported_only_hypervolume")
    cands_df = pd.concat(all_cands, ignore_index=True) if all_cands else pd.DataFrame()

    atomic_write_text(out_dir / "method_seed_metrics.csv", sum_df.to_csv(index=False))
    atomic_write_text(out_dir / "paired_seed_statistics.csv", stats_df.to_csv(index=False))
    atomic_write_text(out_dir / "all_candidates.csv", cands_df.to_csv(index=False))
    atomic_write_json(
        out_dir / "bench_protocol_manifest.json",
        {
            "profile": args.profile,
            "primary_endpoint": bench_cfg["primary_endpoint"],
            "objective_hash": obj_v3.objective_hash(),
            "risk_policy_hash": risk_policy.policy_hash(),
            "runs": len(sum_df),
        },
    )
    logger.info("Phase 3 optimizer benchmark complete (%d runs). Outputs in %s", len(sum_df), out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
