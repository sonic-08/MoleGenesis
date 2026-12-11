# Phase 8 Candidate Verification Ledger Policy

Every candidate in `phase2_candidates.csv` carries an explicit verification tier:
- **Tier 0 (`computational_hypothesis_only`)**: Chemically parseable and domain-checked structure with no cross-model consensus or external reference.
- **Tier 1 (`ridge+rf+gnn_consensus`)**: Cross-model spread across Ridge, Random Forest, and Phase2GNN is `<= 0.75 log10(mol/L)` and candidate is within the applicability domain (`supported` or `borderline`). Still purely computational.
- **Tier 2 (`MoleculeNet_ESOL_<split>`)**: Exact canonical SMILES match to a public ESOL measurement, with explicit `source_dataset_overlap` (`esol_train` / `esol_val` / `esol_test`) so training molecules are never mislabeled as novel discoveries.
- **Tier 4 (Experimental)**: Never claimed without documented external laboratory measurements.
