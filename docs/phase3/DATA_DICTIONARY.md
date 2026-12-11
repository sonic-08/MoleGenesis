# Phase 3 Data Dictionary

Key fields in `phase3_shortlist.csv` and `validation_priority.csv`:
- `candidate_id`: Unique deterministic ID per run.
- `canonical_smiles` / `isomeric_smiles`: Standardized RDKit isomeric canonical SMILES (`ChemistryIdentityPolicy` v3.0.0).
- `inchikey_if_available`: Standard InChIKey or `UNAVAILABLE`.
- `is_supported`: Boolean (`domain_status == "supported"` and within MW/cLogP bounds and not excluded by policy).
- `applicability_similarity`: Max Morgan Tanimoto similarity (`radius=2`) to ESOL training molecules.
- `pred_logS`, `pred_logS_unit`: Predicted ESOL aqueous solubility in `log10(mol/L)`.
- `interval_lower`, `interval_upper`, `interval_validity_warning`: Split-conformal bounds calibrated on `val_cal`, tagged `NOT_VALIDATED_UNDER_SELECTION`.
- `objective_1`, `objective_2`, `objective_3`: Minimization values per `configs/phase3/objectives_v3.yaml`.
- `evidence_class` & `validation_independence`: Decoupled verification tier and data-independence status.
- `measured_logS`: Null (`NaN`) unless an independent `E4_EXPERIMENTAL_MEASUREMENT` record exists under matched conditions.
