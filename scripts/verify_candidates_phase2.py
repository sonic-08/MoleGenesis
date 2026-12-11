"""Phase 8 CLI: Build Tier 0-2 verification ledger and phase2_candidates.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import sha256_file
from molgenesis.config import config_hash, load_config
from molgenesis.phase2.verification import build_verified_candidate_ledger
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 2 candidate shortlist and build ledger.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--run-id", type=str, default="phase2_run", help="Run identifier.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.workdir) / "phase2"
    logger = configure_logging(out_dir / "logs" / "verify_candidates_phase2.log")

    triaged_p = out_dir / "search" / "triaged_candidates_phase2.csv"
    if not triaged_p.exists():
        logger.error("Triaged candidates missing: %s. Run evaluate_candidates_phase2.py first.", triaged_p)
        return 1

    cand_df = pd.read_csv(triaged_p)
    primary_task = cfg["data"]["primary_task"]
    split_p = Path(args.workdir) / "splits" / f"{primary_task}.csv"
    data_h = sha256_file(split_p)[:16] if split_p.exists() else "unknown"

    ledger = build_verified_candidate_ledger(
        cand_df=cand_df,
        workdir=args.workdir,
        out_dir=out_dir,
        run_id=args.run_id,
        cfg_hash=config_hash(cfg)[:16],
        data_hash=data_h,
        top_k_shortlist=int(cfg["phase2"]["verification"].get("top_k_shortlist", 25)),
    )
    logger.info("Verification ledger built: %s", ledger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
