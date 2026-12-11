"""Phase 3 release QA check: CLI --help, no notebooks in repo, and Phase 3 pytest suite."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from molgenesis.artifacts import atomic_write_json
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 release verification checks.")
    parser.add_argument("--config", type=str, default="configs/phase3/smoke.yaml")
    parser.add_argument("--output-dir", type=str, default="experiments/phase3/release/smoke")
    args = parser.parse_args()

    logger = configure_logging()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    # 1. Verify zero .ipynb files in repo (excluding .venv)
    notebooks = [
        str(p)
        for p in Path(".").rglob("*.ipynb")
        if ".venv" not in p.parts
    ]
    if notebooks:
        logger.error("Notebook files found in repository: %s", notebooks)
        return 1

    # 2. Verify --help on all Phase 3 scripts
    scripts = sorted(Path("scripts/phase3").glob("*.py"))
    for sc in scripts:
        proc = subprocess.run([py, str(sc), "--help"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            logger.error("--help failed on %s: %s", sc, proc.stderr)
            return 1

    # 3. Run Phase 3 pytest suite
    proc = subprocess.run([py, "-m", "pytest", "-q", "tests/phase3"], check=False)
    if proc.returncode != 0:
        logger.error("Phase 3 pytest suite failed.")
        return proc.returncode

    atomic_write_json(
        out_dir / "release_verification.json",
        {
            "status": "PASSED",
            "notebooks_in_repo": 0,
            "scripts_help_checked": len(scripts),
            "config": args.config,
        },
    )
    logger.info("Phase 3 release check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
