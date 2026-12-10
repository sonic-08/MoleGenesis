"""Download public MoleculeNet and MOSES datasets with provenance verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from molgenesis.config import load_config
from molgenesis.data import download_datasets
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MOLGENESIS public datasets.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    logger = configure_logging(Path(args.workdir) / "logs" / "download_data.log")
    cfg = load_config(args.config)
    manifest = download_datasets(cfg, args.workdir, overwrite=args.overwrite)
    logger.info("Download complete:\n%s", json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
