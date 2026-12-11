"""Phase 3-B CLI: Audit split boundaries, dataset integrity, and overlaps."""

from __future__ import annotations

import argparse
from pathlib import Path

from molgenesis.artifacts import atomic_write_json
from molgenesis.phase3.chemistry_identity import ChemistryIdentityPolicy
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.phase3.split_audit import verify_split_boundaries
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit dataset splits and chemical identity boundaries.")
    parser.add_argument("--config", type=str, required=True, help="Phase 3 YAML config.")
    parser.add_argument("--data-dir", type=str, required=True, help="Workdir containing splits/ and data/processed/.")
    parser.add_argument("--output-dir", type=str, required=True, help="Phase 3 audits output dir.")
    args = parser.parse_args()

    logger = configure_logging()
    cfg = load_yaml_dict(args.config)
    pol_cfg = load_yaml_dict(cfg["policy_config"])
    policy = ChemistryIdentityPolicy.from_policy_config(pol_cfg)

    dd = Path(args.data_dir)
    gen_p = dd / "data" / "processed" / "generator.csv"
    res = verify_split_boundaries(
        splits_dir=dd / "splits",
        tasks=list(cfg["tasks"]),
        generator_csv=gen_p if gen_p.exists() else None,
        policy=policy,
    )
    out_p = Path(args.output_dir) / "split_integrity_phase3.json"
    atomic_write_json(out_p, res)
    logger.info("Split integrity audit written to %s (any_forbidden_overlap=%s)", out_p, res["any_forbidden_overlap"])
    return 1 if res["any_forbidden_overlap"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
