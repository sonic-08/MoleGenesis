"""Phase 3-H CLI: Validate shortlist against external reference measurements (or record unavailable)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.phase3.validation import validate_against_external_references
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate shortlist against independent measured labels.")
    parser.add_argument("--config", type=str, required=True, help="Phase 3 YAML config.")
    parser.add_argument("--shortlist", type=str, default=None, help="Shortlist CSV path.")
    parser.add_argument("--splits-dir", type=str, default=None, help="Splits dir for training overlap guard.")
    parser.add_argument("--output-dir", type=str, required=True, help="External evidence output dir.")
    args = parser.parse_args()

    logger = configure_logging()
    cfg = load_yaml_dict(args.config)
    ext_cfg = load_yaml_dict(cfg["external_config"])
    out_dir = Path(args.output_dir)

    sl_p = Path(args.shortlist) if args.shortlist else out_dir.parent / "shortlist" / "validation_priority.csv"
    if not sl_p.exists():
        logger.error("Shortlist CSV not found: %s", sl_p)
        return 1

    sl_df = pd.read_csv(sl_p)
    matched_p = out_dir / "matched_identities.csv"
    matched_df = pd.read_csv(matched_p) if matched_p.exists() else None

    train_smiles: set[str] = set()
    if args.splits_dir:
        esol_p = Path(args.splits_dir) / "esol.csv"
        if esol_p.exists():
            edf = pd.read_csv(esol_p)
            train_smiles = set(edf[edf["split"] == "train"]["canonical_smiles"].astype(str))

    ref_csv = ext_cfg.get("measured_solubility", {}).get("reference_csv_path")
    res = validate_against_external_references(
        shortlist_df=sl_df,
        matched_identities_df=matched_df,
        reference_csv_path=ref_csv,
        train_smiles=train_smiles,
        output_dir=out_dir,
    )
    logger.info("External reference validation complete: %s", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
