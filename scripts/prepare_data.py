"""Standardize, deduplicate, and scaffold-split datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from molgenesis.config import load_config
from molgenesis.data import prepare_datasets
from molgenesis.runtime import configure_logging, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare standardized datasets and scaffold splits.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    args = parser.parse_args()

    logger = configure_logging(Path(args.workdir) / "logs" / "prepare_data.log")
    cfg = load_config(args.config, seed_override=args.seed)
    set_seed(int(cfg["seed"]))
    manifest = prepare_datasets(cfg, args.workdir)
    logger.info("Data preparation complete:\n%s", json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
