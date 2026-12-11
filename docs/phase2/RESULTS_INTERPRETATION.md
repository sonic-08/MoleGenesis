# Phase 2 Results Interpretation Guide

1. **Distinguish Provenance Labels**:
   - `reported_only`: Legacy numbers copied from `report.md` whose raw test predictions/checkpoints are absent locally.
   - `recomputed_from_exports`: Statistics recomputed directly from `experiments/legacy/run_20261211_033004/summary.csv` and `candidates.csv`.
   - `reproduced_from_phase2_source`: Freshly computed from Phase 2 scripts and saved predictions.
2. **Protocol A vs Protocol B**:
   - Under `A_equal_attempts`, repeated VAE decodes consume raw proposals (`cache_hits`).
   - Under `B_equal_unique`, all methods are compared at equal unique predictor calls (with any shortfall flagged via `budget_shortfall`).
3. **Reading `domain_status`**:
   - `supported` (`max_tanimoto >= 0.30`): Within training chemical neighborhood.
   - `borderline` (`0.22 <= max_tanimoto < 0.30`): Elevated extrapolation uncertainty.
   - `unsupported` (`< 0.22` or descriptor out-of-range): Explicit `ABSTAIN` recommended; excluded from `pareto_feasible` hypervolume.
