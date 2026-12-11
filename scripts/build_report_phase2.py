"""Phase 10 CLI: Build PHASE2_RESEARCH_REPORT.md, PNG plots, and final_manifest.json."""

from __future__ import annotations

import argparse

from molgenesis.config import load_config
from molgenesis.phase2.reporting import build_phase2_report
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 2 research report and final manifest.")
    parser.add_argument("--config", type=str, default="configs/phase2_smoke.yaml", help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = configure_logging()
    res = build_phase2_report(args.workdir, cfg)
    logger.info("Phase 2 report generated: %s", res["report_path"])
    logger.info("Phase 2 final manifest generated: %s", res["manifest_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
