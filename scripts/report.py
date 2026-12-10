"""Generate research report and PNG plots from run artifacts."""

from __future__ import annotations

import argparse

from molgenesis.artifacts import RunManifest, resolve_run_dir
from molgenesis.config import config_hash, load_config
from molgenesis.reporting import generate_research_report
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate MOLGENESIS research report.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = resolve_run_dir(args.workdir)
    logger = configure_logging(run_dir / "logs" / "report.log")
    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=config_hash(cfg), seed=int(cfg["seed"]), device="cpu"
    )

    manifest.start_stage("report")
    try:
        res = generate_research_report(args.workdir, run_dir, cfg)
        logger.info("Report generated at %s", res["report_path"])
        manifest.complete_stage("report", outputs={"report_md": res["report_path"]})
        return 0
    except Exception as exc:
        manifest.fail_stage("report", str(exc))
        logger.exception("Report generation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
