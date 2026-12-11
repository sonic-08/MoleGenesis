# Phase 3 Scientific Protocol

1. **Evidence Classes (`E0`–`E4`)**:
   - `E0_COMPUTATIONAL_ONLY`: Structure + predicted property only.
   - `E1_MODEL_AGREEMENT`: Ridge, Random Forest, and GNN consensus (`cross_model_std <= 0.75`) within supported domain.
   - `E2_REFERENCE_IDENTITY`: Matched public DB or dataset record (annotated with `validation_independence` so training matches are never treated as blind confirmations).
   - `E3_INDEPENDENT_CALCULATION`: Separately executed documented physical/computational reference.
   - `E4_EXPERIMENTAL_MEASUREMENT`: Qualified measured aqueous solubility with temperature, pH, units, and zero training overlap.
2. **Primary Endpoint**: `supported_only_hypervolume_at_equal_unique_calls` (`Protocol B_equal_unique`, `domain_status == "supported"` only).
3. **Negative Results Policy**: If `nsga2_blind` or `library_screen` matches or outperforms `nsga2_uncertainty_v3`, report the negative outcome directly without post-hoc metric switching.
