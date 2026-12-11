"""Phase 3-E CLI: Audit objective formulas, dominance, and supported-only hypervolume."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_text
from molgenesis.phase3.objectives import ObjectivesV3, audit_phase2_objectives_and_fronts
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit objectives, Pareto membership, and hypervolume.")
    parser.add_argument("--candidates", type=str, required=True, help="Path to candidate CSV.")
    parser.add_argument("--objective-config", type=str, required=True, help="Path to objectives_v3.yaml.")
    parser.add_argument("--policy", type=str, required=True, help="Path to candidate_policy_v3.yaml.")
    parser.add_argument("--output-dir", type=str, required=True, help="Audits output directory.")
    args = parser.parse_args()

    logger = configure_logging()
    cand_p = Path(args.candidates)
    if not cand_p.exists():
        logger.error("Candidates CSV not found: %s", cand_p)
        return 1

    obj_cfg = load_yaml_dict(args.objective_config)
    pol_cfg = load_yaml_dict(args.policy)
    obj_v3 = ObjectivesV3(obj_cfg, pol_cfg)

    cand_df = pd.read_csv(cand_p)
    res = audit_phase2_objectives_and_fronts(cand_df, obj_v3)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_dir / "objective_formula_audit.csv", pd.DataFrame(res["formula_audit"]).to_csv(index=False))
    atomic_write_text(out_dir / "hypervolume_reconciliation.csv", pd.DataFrame(res["hypervolume_reconciliation"]).to_csv(index=False))
    atomic_write_text(out_dir / "pareto_membership_recomputed.csv", res["membership_df"].to_csv(index=False))
    atomic_write_text(out_dir / "supported_only_front.csv", res["supported_front_df"].to_csv(index=False))

    md = [
        "# Phase 3 Pareto and Objective Audit",
        "",
        f"- **Objective Version**: `{obj_v3.version}` (hash `{obj_v3.objective_hash()[:16]}`)",
        f"- **Candidate Rows Audited**: {res['rows']}",
        "",
        "## Hypervolume by Comparison Population",
        *[
            f"- `{r['population']}`: N={r['candidate_count']}, Pareto={r['pareto_count']}, HV={r['hypervolume']:.4f}"
            for r in res["hypervolume_reconciliation"]
        ],
    ]
    atomic_write_text(out_dir / "pareto_and_objectives.md", "\n".join(md) + "\n")
    logger.info("Objective & Pareto audit complete under %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
