"""Phase 3-G CLI: Build evidence-gated exploration shortlist and validation priority list."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.config import config_hash
from molgenesis.phase3.chemistry_identity import ChemistryIdentityPolicy
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.phase3.ranking import build_phase3_shortlists
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 3 evidence-gated molecular shortlists.")
    parser.add_argument("--config", type=str, required=True, help="Path to candidate_policy_v3.yaml.")
    parser.add_argument("--objective-config", type=str, default="configs/phase3/objectives_v3.yaml")
    parser.add_argument("--candidates", type=str, required=True, help="Candidates CSV.")
    parser.add_argument("--splits-dir", type=str, default=None, help="Optional splits dir for training overlap & controls.")
    parser.add_argument("--output-dir", type=str, required=True, help="Shortlist output dir.")
    parser.add_argument("--run-id", type=str, default="phase3_run")
    args = parser.parse_args()

    logger = configure_logging()
    cand_p = Path(args.candidates)
    if not cand_p.exists():
        logger.error("Candidates CSV missing: %s", cand_p)
        return 1

    pol_cfg = load_yaml_dict(args.config)
    obj_cfg = load_yaml_dict(args.objective_config)
    identity_policy = ChemistryIdentityPolicy.from_policy_config(pol_cfg)

    cand_df = pd.read_csv(cand_p)
    train_smiles: set[str] = set()
    control_df: pd.DataFrame | None = None
    if args.splits_dir:
        esol_p = Path(args.splits_dir) / "esol.csv"
        if esol_p.exists():
            edf = pd.read_csv(esol_p)
            train_smiles = set(edf[edf["split"] == "train"]["canonical_smiles"].astype(str))
            control_df = edf[edf["split"] == "test"].copy()

    res = build_phase3_shortlists(
        cand_df=cand_df,
        pol_cfg=pol_cfg,
        obj_cfg=obj_cfg,
        identity_policy=identity_policy,
        train_smiles=train_smiles,
        output_dir=args.output_dir,
        control_df=control_df,
        run_id=args.run_id,
        model_hash="",
        data_hash=config_hash({"splits": str(args.splits_dir)})[:16],
    )
    logger.info("Phase 3 shortlist complete: %s", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
