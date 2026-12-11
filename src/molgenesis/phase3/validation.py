"""Phase 3-H: Independent experimental reference validation with strict condition & overlap checks."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.phase3.chemistry_identity import ChemistryIdentityPolicy


def validate_against_external_references(
    shortlist_df: pd.DataFrame,
    matched_identities_df: pd.DataFrame | None,
    reference_csv_path: str | Path | None,
    train_smiles: set[str],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Validate shortlist against an independent measured solubility CSV if available."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pol = ChemistryIdentityPolicy()

    pubchem_map = {}
    if matched_identities_df is not None and not matched_identities_df.empty:
        for _, r in matched_identities_df.iterrows():
            pubchem_map[str(r["query_smiles"])] = r.to_dict()

    ext_records: dict[str, dict[str, Any]] = {}
    if reference_csv_path is not None and Path(reference_csv_path).exists():
        ref_df = pd.read_csv(reference_csv_path)
        for _, r in ref_df.iterrows():
            ident = pol.normalize(str(r.get("smiles", r.get("canonical_smiles", ""))))
            if ident.valid and ident.canonical_isomeric_smiles:
                ext_records[ident.canonical_isomeric_smiles] = r.to_dict()

    ledger_rows = []
    valid_pairs = []
    for _, r in shortlist_df.iterrows():
        smi = str(r["canonical_smiles"])
        pc = pubchem_map.get(smi, {})
        pc_status = str(pc.get("pubchem_identity_status", r.get("pubchem_identity_status", "NOT_QUERIED")))
        in_train = smi in train_smiles or bool(r.get("training_overlap", False))

        ext = ext_records.get(smi)
        if ext is not None and not in_train:
            unit_ok = str(ext.get("unit", "")) == "log10(mol/L)"
            cond_ok = pd.notna(ext.get("temperature_c")) and pd.notna(ext.get("ph"))
            if unit_ok and cond_ok:
                val = float(ext["measured_logS"])
                rev_status = "VALIDATED_INDEPENDENT_MEASUREMENT"
                ev_class = "E4_EXPERIMENTAL_MEASUREMENT"
                val_ind = "independent_external"
                valid_pairs.append((float(r["pred_logS"]), val))
            else:
                val = np.nan
                rev_status = "CONDITION_MISMATCH"
                ev_class = "E2_REFERENCE_IDENTITY"
                val_ind = "independent_external"
            ledger_rows.append(
                {
                    "candidate_id": r["candidate_id"],
                    "canonical_smiles": smi,
                    "pubchem_identity_status": pc_status,
                    "reference_id": ext.get("reference_id", ""),
                    "source_url_or_doi": ext.get("source_url_or_doi", ""),
                    "extraction_date": ext.get("extraction_date", dt.date.today().isoformat()),
                    "original_value": ext.get("original_value", ext.get("measured_logS")),
                    "original_unit": ext.get("unit", ""),
                    "converted_value": val,
                    "measurement_conditions": f"T={ext.get('temperature_c')}C,pH={ext.get('ph')}",
                    "training_overlap_status": "none",
                    "matched_identity_level": "canonical_isomeric",
                    "review_status": rev_status,
                    "evidence_class": ev_class,
                    "validation_independence": val_ind,
                }
            )
        else:
            ledger_rows.append(
                {
                    "candidate_id": r["candidate_id"],
                    "canonical_smiles": smi,
                    "pubchem_identity_status": pc_status,
                    "reference_id": None,
                    "source_url_or_doi": None,
                    "extraction_date": dt.date.today().isoformat(),
                    "original_value": None,
                    "original_unit": None,
                    "converted_value": np.nan,
                    "measurement_conditions": "INSUFFICIENT_METADATA",
                    "training_overlap_status": "training_overlap" if in_train else "none",
                    "matched_identity_level": pc_status,
                    "review_status": "TRAINING_OVERLAP_EXCLUDED" if in_train else "NO_INDEPENDENT_MEASURED_LABEL",
                    "evidence_class": "E2_REFERENCE_IDENTITY" if (in_train or pc_status.startswith("FOUND")) else str(r.get("evidence_class", "E0_COMPUTATIONAL_ONLY")),
                    "validation_independence": "training_overlap" if in_train else str(r.get("validation_independence", "unknown")),
                }
            )

    ledger_df = pd.DataFrame(ledger_rows)
    atomic_write_text(out / "experimental_label_evidence.csv", ledger_df.to_csv(index=False))

    flow_rows = [
        {"stage": "shortlist_input", "count": int(len(shortlist_df))},
        {"stage": "pubchem_identity_matched", "count": int(ledger_df["pubchem_identity_status"].astype(str).str.startswith("FOUND").sum()) if not ledger_df.empty else 0},
        {"stage": "independent_valid_measured_logS", "count": int(len(valid_pairs))},
    ]
    atomic_write_text(out / "evidence_screening_flow.csv", pd.DataFrame(flow_rows).to_csv(index=False))

    status = "VALIDATED_SUBSET" if len(valid_pairs) >= 1 else "EXTERNAL_PROPERTY_VALIDATION_NOT_POSSIBLE"
    mae = float(np.mean([abs(p - m) for p, m in valid_pairs])) if valid_pairs else None
    summary = {
        "status": status,
        "shortlist_total": int(len(shortlist_df)),
        "valid_independent_labels": int(len(valid_pairs)),
        "independent_mae": mae,
    }
    atomic_write_json(out / "external_validation_summary.json", summary)
    return summary
