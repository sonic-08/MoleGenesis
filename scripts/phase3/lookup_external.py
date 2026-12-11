"""Phase 3-H CLI: Optional PubChem identity lookup for shortlisted molecules."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molgenesis.artifacts import atomic_write_text
from molgenesis.phase3.external_evidence import PubChemLookupClient
from molgenesis.phase3.provenance import load_yaml_dict
from molgenesis.runtime import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Optional PubChem identity lookup for Phase 3 shortlist.")
    parser.add_argument("--shortlist", type=str, required=True, help="Shortlist CSV (e.g. validation_priority.csv).")
    parser.add_argument("--config", type=str, default="configs/phase3/external_validation.yaml")
    parser.add_argument("--max-requests", type=int, default=50)
    parser.add_argument("--offline", action="store_true", help="Do not make network requests; read cache only.")
    parser.add_argument("--output-dir", type=str, required=True, help="External evidence output dir.")
    args = parser.parse_args()

    logger = configure_logging()
    sl_p = Path(args.shortlist)
    if not sl_p.exists():
        logger.error("Shortlist CSV missing: %s", sl_p)
        return 1

    ext_cfg = load_yaml_dict(args.config)
    pub_cfg = ext_cfg["pubchem"]
    offline = args.offline or bool(pub_cfg.get("offline_default", True))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = PubChemLookupClient(
        cache_path=out_dir / "pubchem_lookup_cache.jsonl",
        base_url=str(pub_cfg["base_url"]),
        timeout_seconds=int(pub_cfg["timeout_seconds"]),
        max_retries=int(pub_cfg["max_retries"]),
        min_interval_seconds=float(pub_cfg["min_interval_seconds"]),
        offline=offline,
    )

    df = pd.read_csv(sl_p).head(min(int(args.max_requests), int(pub_cfg.get("max_requests", 50))))
    rows = []
    for _, r in df.iterrows():
        smi = str(r["canonical_smiles"])
        ik = str(r.get("inchikey_if_available", ""))
        rows.append(client.lookup_smiles(smi, inchikey=ik if ik and ik != "UNAVAILABLE" else None))

    out_df = pd.DataFrame(rows)
    atomic_write_text(out_dir / "matched_identities.csv", out_df.to_csv(index=False))
    logger.info("PubChem identity lookup complete (offline=%s, rows=%d).", offline, len(out_df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
