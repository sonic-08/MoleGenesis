"""Phase 1 CLI: Audit legacy run_20261211_033004 exports and workspace configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from molgenesis.config import load_config
from molgenesis.phase2.audit import audit_data_and_splits, audit_legacy_exports
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit legacy MOLGENESIS exports and Phase 2 data integrity.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory for Phase 2 outputs.")
    parser.add_argument(
        "--baseline-dir",
        type=str,
        default="experiments/legacy/run_20261211_033004",
        help="Directory containing immutable legacy exports.",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Optional run ID.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without writing outputs.")
    args = parser.parse_args()

    logger = configure_logging()
    cfg = load_config(args.config)
    leg = Path(args.baseline_dir)
    if not leg.exists():
        logger.error("Legacy baseline directory not found: %s", leg)
        return 1

    if args.dry_run:
        logger.info("Dry-run OK: config=%s, baseline_dir=%s", args.config, leg)
        return 0

    out_dir = Path(args.workdir) / "phase2_audit"
    result = audit_legacy_exports(leg, out_dir)
    logger.info("Legacy audit complete. Saved to %s", out_dir / "phase2_baseline_metrics.json")
    logger.info("Legacy candidate summary:\n%s", json.dumps(result["candidates_audit"], indent=2))

    primary_task = cfg["data"]["primary_task"]
    if (Path(args.workdir) / "splits" / f"{primary_task}.csv").exists():
        data_res = audit_data_and_splits(cfg, args.workdir, out_dir)
        logger.info("Data & split audit complete. Any leakage=%s", data_res["split_manifest"]["any_leakage"])
        if data_res["split_manifest"]["any_leakage"]:
            logger.error("Leakage detected in splits!")
            return 1
    else:
        logger.info("No prepared splits found in %s yet; skipped data/split audit.", args.workdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
