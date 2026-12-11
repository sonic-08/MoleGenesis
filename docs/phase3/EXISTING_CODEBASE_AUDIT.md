# MOLGENESIS Phase 3 — Existing Codebase Audit

**Audit Date:** 2026-12-11  
**Workspace Root:** `s:\Projects\Molegenesis`

## 1. Local Workspace Inventory

- **Phase 1 Package (`src/molgenesis/`)**: `__init__.py`, `config.py`, `runtime.py`, `artifacts.py`, `chemistry.py`, `data.py`, `splits.py`, `features.py`, `baseline.py`, `graph.py`, `gnn.py`, `uncertainty.py`, `tokenizer.py`, `vae.py`, `search.py`, `evaluation.py`, `reporting.py`.
- **Phase 2 Package (`src/molgenesis/phase2/`)**: `audit.py`, `benchmark_protocol.py`, `calibration.py`, `candidate_constraints.py`, `diverse_selection.py`, `domain.py`, `generator_metrics.py`, `objective_contract.py`, `pareto.py`, `prediction_metrics.py`, `reporting.py`, `result_schema.py`, `verification.py`.
- **Scripts (`scripts/`)**: 14 Phase 1 scripts + 13 Phase 2 scripts.
- **Legacy Archive (`experiments/legacy/run_20261211_033004/`)**: `report.md`, `summary.csv`, `candidates.csv` (70 rows), `LEGACY_NOTE.md`.
- **Missing Inputs Locally (`MISSING_INPUT`)**:
  - `PHASE2_RESEARCH_REPORT.md`
  - `benchmark_summary_phase2.csv`
  - `phase2_candidates.csv`
  - `dashboard_phase2.html`
  - Phase 2 trained checkpoints (`best_phase2_vae.pt`, `member_*.pt`, `classical_bundle.joblib`) and raw `data/` / `splits/` (these exist in the owner's Google Colab runtime, not in the local git repository).

## 2. Exact Reconciliation Findings from Source Inspection

1. **H3 Hypervolume vs Protocol A/B Mean Discrepancy (`src/molgenesis/phase2/reporting.py`)**:
   - In `reporting.py` line 183, `b_agg = bench_df.groupby("method")["feasible_hypervolume"].mean()` averaged `feasible_hypervolume` across **both** Protocol A (`1000 attempts`) and Protocol B (`250 unique calls`).
   - Checking the Phase 2 reported numbers: `(3.9137 + 3.5520)/2 = 3.73285 ≈ 3.733` (`library_screen`), `(4.1637 + 3.9759)/2 = 4.0698 ≈ 4.070` (`nsga2_blind`), and `(3.8879 + 3.6607)/2 = 3.7743 ≈ 3.774` (`nsga2_uncertainty`).
   - **Phase 3 fix**: Never pool Protocol A and Protocol B hypervolumes when evaluating hypotheses or summary tables.
2. **Phase 2 Objective & Feasibility Semantics (`src/molgenesis/phase2/candidate_constraints.py`, `objective_contract.py`)**:
   - `pareto_feasible = (domain_status != "unsupported") and (120 <= mol_weight <= 450)` (includes both `supported` and `borderline`).
   - `is_pareto` is evaluated per-method/per-seed over `pareto_feasible` rows, and then `phase2_candidates.csv` deduplicates by `canonical_smiles` while keeping `is_pareto` from the source run—explaining why 8,714 rows are `pareto_feasible` and 369 are marked `is_pareto` (81 `supported` + 288 `borderline`).
   - **Phase 3 fix**: Introduce `SUPPORTED_ONLY_FRONT` recomputed strictly over `domain_status == "supported"` candidates.
3. **Verification Tiers (`src/molgenesis/phase2/verification.py`)**:
   - Phase 2 `Tier 2` matched `esol.csv` across all splits (including `esol_train`).
   - **Phase 3 fix**: Separate evidence class (`E0..E4`) from `validation_independence` (`training_overlap`, `model_selection_overlap`, `independent_holdout`, `independent_external`).

## 3. Dependency Check

- Local `.venv` verified earlier with Python 3.12.10, PyTorch 2.15.0, RDKit 2026.9.3, scikit-learn 1.10.0, pymoo 0.6.2, selfies 2.2.0, matplotlib 3.11.2, pandas 2.3.3, numpy 2.5.5, requests 2.34.2, pytest 9.2.0.
