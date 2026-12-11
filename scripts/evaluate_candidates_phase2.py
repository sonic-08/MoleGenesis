"""Phase 8 CLI: Triage raw Phase 2 candidates into feasible Pareto & diverse shortlist."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.config import load_config
from molgenesis.phase2.diverse_selection import select_diverse_feasible
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate and triage Phase 2 candidates.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.workdir) / "phase2"
    logger = configure_logging(out_dir / "logs" / "evaluate_candidates_phase2.log")

    raw_p = out_dir / "search" / "raw_candidates_phase2.csv"
    if not raw_p.exists():
        logger.error("Raw candidates file missing: %s. Run benchmark_search_phase2.py first.", raw_p)
        return 1

    df = pd.read_csv(raw_p)
    if df.empty:
        atomic_write_text(out_dir / "search" / "triaged_candidates_phase2.csv", df.to_csv(index=False))
        atomic_write_json(out_dir / "search" / "triage_summary_phase2.json", {"total": 0, "feasible": 0})
        return 0

    # Deduplicate by canonical_smiles prioritizing feasible + Pareto + highest pred_logS
    dedup = (
        df.sort_values(["pareto_feasible", "is_pareto", "pred_logS"], ascending=[False, False, False])
        .drop_duplicates("canonical_smiles")
        .reset_index(drop=True)
    )
    top_k = int(cfg["phase2"]["verification"].get("top_k_shortlist", 25))
    div_idx = set(
        select_diverse_feasible(
            dedup["canonical_smiles"].astype(str).tolist(),
            dedup["pareto_feasible"].astype(bool).tolist(),
            k=top_k,
        )
    )
    dedup["selected_diverse_shortlist"] = [i in div_idx for i in range(len(dedup))]
    atomic_write_text(out_dir / "search" / "triaged_candidates_phase2.csv", dedup.to_csv(index=False))

    summary = {
        "total_unique_candidates": int(len(dedup)),
        "feasible_count": int(dedup["pareto_feasible"].sum()),
        "supported_count": int((dedup["domain_status"] == "supported").sum()),
        "borderline_count": int((dedup["domain_status"] == "borderline").sum()),
        "unsupported_count": int((dedup["domain_status"] == "unsupported").sum()),
        "shortlist_diverse_count": int(len(div_idx)),
    }
    atomic_write_json(out_dir / "search" / "triage_summary_phase2.json", summary)
    logger.info("Candidate triage complete: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
