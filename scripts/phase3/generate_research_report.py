"""Phase 3-I CLI: Generate all Phase 3 reports and publication figures from run outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.phase3.reporting import generate_phase3_reports
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 3 reports and figures.")
    parser.add_argument("--config", type=str, default="configs/phase3/smoke.yaml")
    parser.add_argument("--run-root", type=str, required=True, help="Root directory of Phase 3 outputs.")
    parser.add_argument("--output-dir", type=str, required=True, help="Reports output directory.")
    args = parser.parse_args()

    logger = configure_logging()
    cfg = load_yaml_dict(args.config)
    res = generate_phase3_reports(Path(args.run_root), Path(args.output_dir), cfg)
    logger.info("Phase 3 reports generated at %s", res["report_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
