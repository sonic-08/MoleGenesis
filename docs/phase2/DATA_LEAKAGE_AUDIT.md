# Phase 2 Data & Leakage Audit Policy

## Standardization & Duplicate Policy
- Single versioned RDKit standardization policy (`chemistry.domain_version: 2.0.0`):
  - Rejects empty/invalid SMILES, disconnected fragments/salts (`allow_disconnected: false`), unsupported elements, radicals, isotopes, heavy-atom counts outside `[3, 50]`, `MW > 700 Da`, and conservative reactive SMARTS patterns.
  - Preserves stereochemistry (`isomericSmiles=True, canonical=True`).
  - Deduplicates by `canonical_smiles`; conflicting duplicate measurements (`std > 0.5`) are rejected and logged to `data/rejections.csv` rather than silently overwritten.

## Multi-Boundary Leakage Verification
`molgenesis.phase2.audit.audit_data_and_splits` computes pairwise canonical SMILES and Murcko scaffold overlaps across all four partition roles:
- `train` vs `val_select`
- `train` vs `val_cal`
- `train` vs `test`
- `val_select` vs `val_cal`
- `val_select` vs `test`
- `val_cal` vs `test`
- `generator (MOSES)` vs all held-out (`val_select`, `val_cal`, `test`) canonical SMILES and scaffolds

Machine-readable outputs (`data_manifest_phase2.json`, `split_manifest_phase2.json`, `exclusion_list.json`) are generated on every Phase 2 run with SHA-256 checksums.
