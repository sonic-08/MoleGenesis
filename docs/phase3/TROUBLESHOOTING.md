# Phase 3 Troubleshooting Guide

- **`MISSING_INPUT` / exit code 2 from `reproduce_predictors.py`**: Phase 2 checkpoints were not passed or do not exist in `--checkpoint-dir`. Run Phase 2 first or pass `--checkpoint-dir` pointing to your saved Phase 2 checkpoints.
- **`Refusing to resume checkpoint: hash mismatch`**: `objectives_v3.yaml`, `candidate_policy_v3.yaml`, or model hashes changed since checkpoint creation. Start a fresh `--run-id` or new `--output-dir`.
- **`OFFLINE_NOT_CACHED` in `matched_identities.csv`**: `lookup_external.py` ran in default `--offline` mode without a prior cache. Pass `--external-lookup` to `run_phase3.py` (or omit `--offline` on `lookup_external.py`) when online PubChem queries are desired.
