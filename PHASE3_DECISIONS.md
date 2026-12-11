# MOLGENESIS Phase 3 Decisions Log

1. **Non-destructive Additive Namespace**: All Phase 3 modules reside in `src/molgenesis/phase3/` (with thin adapters to `src/molgenesis/phase2/` and `src/molgenesis/`), scripts in `scripts/phase3/`, configs in `configs/phase3/`, tests in `tests/phase3/`, and docs in `docs/phase3/`. Zero Phase 1/2 files were rewritten.
2. **Protocol Separation**: Phase 3 strictly separates `A_equal_attempts`, `B_equal_unique`, and optional `C_equal_wallclock` in all hypothesis evaluation and reporting, correcting the Phase 2 pooled-protocol summary.
3. **Supported-Only Primary Shortlist**: Borderline candidates (`0.22 <= Tanimoto < 0.30`) are excluded from `SUPPORTED_ONLY_FRONT` and `CONSERVATIVE_TOP_K`, appearing only in `UNCERTAINTY_STUDY_SET` for stress-testing.
4. **Evidence Ontology Separation**: `E0..E4` is decoupled from `validation_independence` so training-set matches (`E2_REFERENCE_IDENTITY` + `training_overlap`) can never be counted as blind external validation.
5. **No Mandatory External API / Parquet**: External PubChem lookups default to offline/disabled unless explicitly invoked via `lookup_external.py` without `--offline`, and tabular exports default to standard CSV with SHA-256 checksums to avoid optional `pyarrow` conflicts in Colab.
