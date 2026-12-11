"""Phase 7 CLI: Fair multi-protocol search benchmark across methods and seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.config import load_config
from molgenesis.phase2.benchmark_protocol import run_single_phase2_search
from molgenesis.phase2.domain import ApplicabilityDomainPolicy
from molgenesis.phase2.objective_contract import ObjectiveContract
from molgenesis.runtime import configure_logging, resolve_device, set_seed
from molgenesis.uncertainty import ConformalCalibrator
from molgenesis.vae import load_vae_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Phase 2 search methods under Protocols A & B.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"], help="Device.")
    args = parser.parse_args()

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["runtime"]["device"], allow_fallback=True)

    out_dir = Path(args.workdir) / "phase2"
    logger = configure_logging(out_dir / "logs" / "benchmark_search_phase2.log")

    primary_task = cfg["data"]["primary_task"]
    sum_p = out_dir / "predictors" / f"{primary_task}_predictor_summary.json"
    cal_p = out_dir / "calibration" / f"{primary_task}_calibration_phase2.json"
    vae_p = out_dir / "checkpoints" / "generator" / "best_phase2_vae.pt"
    if not (sum_p.exists() and cal_p.exists() and vae_p.exists()):
        logger.error("Required Phase 2 predictor/calibration/VAE artifacts missing in %s", out_dir)
        return 1

    pred_summary = json.loads(sum_p.read_text(encoding="utf-8"))
    cal_suite = json.loads(cal_p.read_text(encoding="utf-8"))
    # Select alpha=0.10 constant or scaled_std calibrator
    cal_entries = [c for c in cal_suite["comparisons"] if abs(c["alpha"] - 0.10) < 1e-6]
    chosen_cal = cal_entries[-1] if cal_entries else cal_suite["comparisons"][0]
    calibrator = ConformalCalibrator.from_dict(chosen_cal["calibrator_state"])

    vae, tokenizer, _ = load_vae_model(vae_p, device=device)

    split_df = pd.read_csv(Path(args.workdir) / "splits" / f"{primary_task}.csv")
    train_smiles = split_df[split_df["split"] == "train"]["canonical_smiles"].astype(str).tolist()
    known_sources = {
        str(r["canonical_smiles"]): f"{primary_task}_{r['split']}"
        for _, r in split_df.iterrows()
    }
    gen_df = pd.read_csv(Path(args.workdir) / "data" / "processed" / "generator.csv")
    library_smiles = gen_df["canonical_smiles"].astype(str).tolist()
    for smi in library_smiles:
        known_sources.setdefault(smi, "moses_generator")

    domain_policy = ApplicabilityDomainPolicy.from_config(train_smiles, cfg)
    contract = ObjectiveContract.from_config(cfg)
    contract.save(out_dir / "search" / "objective_contract.json")

    s_cfg = cfg["phase2"]["search"]
    methods = list(s_cfg["methods"])
    seeds = [int(s) for s in cfg["seeds"]]
    protocols = [
        ("A_equal_attempts", int(s_cfg["attempted_budget"])),
        ("B_equal_unique", int(s_cfg["unique_predictor_budget"])),
    ]

    summary_rows = []
    trajectories = []
    best_candidates = []

    for proto, limit in protocols:
        for method in methods:
            for s in seeds:
                res = run_single_phase2_search(
                    method_name=method,
                    protocol=proto,
                    budget_limit=limit,
                    vae=vae,
                    tokenizer=tokenizer,
                    task=primary_task,
                    predictor_summary=pred_summary,
                    phase2_dir=out_dir,
                    calibrator=calibrator,
                    domain_policy=domain_policy,
                    contract=contract,
                    library_smiles=library_smiles,
                    known_smiles_sources=known_sources,
                    cfg=cfg,
                    device=device,
                    seed=s,
                    apply_domain_constraint=True,
                    temperature=1.0,
                )
                summ = dict(res["summary"])
                traj = summ.pop("hv_trajectory", [])
                for t in traj:
                    trajectories.append({"method": method, "protocol": proto, "seed": s, **t})
                summary_rows.append(summ)
                if not res["candidates_df"].empty:
                    best_candidates.append(res["candidates_df"])

    sum_df = pd.DataFrame(summary_rows)
    atomic_write_text(out_dir / "search" / "benchmark_summary_phase2.csv", sum_df.to_csv(index=False))
    atomic_write_text(out_dir / "search" / "hv_trajectories_phase2.csv", pd.DataFrame(trajectories).to_csv(index=False))

    all_cands = pd.concat(best_candidates, ignore_index=True) if best_candidates else pd.DataFrame()
    atomic_write_text(out_dir / "search" / "raw_candidates_phase2.csv", all_cands.to_csv(index=False))

    agg = (
        sum_df.groupby(["protocol", "method"], as_index=False)
        .agg(
            feasible_hv_mean=("feasible_hypervolume", "mean"),
            feasible_hv_std=("feasible_hypervolume", "std"),
            unique_calls_mean=("unique_predictor_calls", "mean"),
            feasible_count_mean=("feasible_count", "mean"),
            wall_time_mean=("wall_time_sec", "mean"),
        )
        .to_dict(orient="records")
    )
    atomic_write_json(out_dir / "search" / "benchmark_aggregated_phase2.json", agg)
    logger.info("Phase 2 fair search benchmark complete (%d runs).", len(sum_df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
