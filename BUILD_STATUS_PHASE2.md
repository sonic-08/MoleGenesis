# MOLGENESIS Phase 2 Build Status

Last updated: 2026-12-11

## Phase Progress

- [x] **Phase 0**: Workspace audit & immutable legacy archive (`experiments/legacy/run_20261211_033004/`, `docs/phase2/BASELINE_AUDIT.md`)
- [x] **Phase 1**: Legacy export validation & recomputation (`src/molgenesis/phase2/audit.py`, `scripts/audit_phase2.py`)
- [x] **Phase 2**: Data integrity, splits & evaluation contract (`src/molgenesis/phase2/audit.py`, `docs/phase2/DATA_LEAKAGE_AUDIT.md`, `docs/phase2/SCIENTIFIC_PROTOCOL.md`)
- [x] **Phase 3**: Property prediction diagnosis & tuning (`src/molgenesis/phase2/prediction_metrics.py`, `scripts/tune_predictors_phase2.py`, `scripts/evaluate_predictors_phase2.py`, `docs/phase2/MODEL_SELECTION.md`)
- [x] **Phase 4**: Molecular generator diagnosis & redesign (`src/molgenesis/phase2/generator_metrics.py`, `scripts/train_generator_phase2.py`, `scripts/diagnose_generator_phase2.py`, `docs/phase2/GENERATOR_DIAGNOSIS.md`)
- [x] **Phase 5**: Calibration, uncertainty & applicability domain (`src/molgenesis/phase2/domain.py`, `src/molgenesis/phase2/calibration.py`, `scripts/calibrate_phase2.py`)
- [x] **Phase 6**: Formal objectives & Pareto/hypervolume audit (`src/molgenesis/phase2/objective_contract.py`, `src/molgenesis/phase2/pareto.py`, `docs/phase2/OBJECTIVE_AUDIT.md`)
- [x] **Phase 7**: Fair optimizer benchmarks (`src/molgenesis/phase2/benchmark_protocol.py`, `src/molgenesis/phase2/candidate_constraints.py`, `src/molgenesis/phase2/diverse_selection.py`, `scripts/benchmark_search_phase2.py`, `docs/phase2/OPTIMIZER_COMPARISON.md`)
- [x] **Phase 8**: Candidate selection & verification ledger (`src/molgenesis/phase2/result_schema.py`, `src/molgenesis/phase2/verification.py`, `scripts/evaluate_candidates_phase2.py`, `scripts/verify_candidates_phase2.py`, `docs/phase2/VALIDATION_LEDGER.md`)
- [x] **Phase 9**: Model explanations & interpretability (`scripts/ablate_phase2.py`)
- [x] **Phase 10**: Statistics, ablations & scientific claims (`src/molgenesis/phase2/reporting.py`, `scripts/build_report_phase2.py`)
- [x] **Phase 11**: Upgraded offline Phase 2 dashboard (`scripts/build_dashboard_phase2.py`)
- [x] **Phase 12**: Full Phase 2 QA, smoke orchestrator & Colab runbook (`scripts/run_phase2.py`, `tests/phase2/*`, `docs/phase2/COLAB_RUNBOOK.md`, `docs/phase2/LIMITATIONS.md`, `docs/phase2/RESULTS_INTERPRETATION.md`)

## Test Results

- `python -m pytest tests/phase2 -q`: **14 passed** (CPU unit tests + end-to-end synthetic `test_smoke_pipeline.py`).
- `python -m pytest -q`: **32 passed** in 4m52s (18 legacy tests + 14 Phase 2 tests, 0 failures, 0 skipped).

## Unverified Locally (Run in Colab)

- CUDA / T4 GPU execution (`cuda_available: false` locally).
- Full `configs/phase2_research.yaml` benchmark on downloaded MoleculeNet + 20,000 MOSES datasets.

## Next Executable Commands (Google Colab)

```bash
python scripts/doctor.py --device auto
python -m pytest -q
python scripts/run_phase2.py --config configs/phase2_smoke.yaml --workdir /content/molgenesis-p2-smoke --device auto
python scripts/run_phase2.py --config configs/phase2_research.yaml --workdir /content/molgenesis-p2-work --device auto
```
