# MOLGENESIS Build Status

Last updated: 2026-12-10

## Phase Progress

- [x] Repository scaffolding & configuration (`pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `configs/smoke.yaml`, `configs/research.yaml`, `.gitignore`, `LICENSE`)
- [x] Phase A: Runtime & foundations (`config.py`, `runtime.py`, `artifacts.py`, `doctor.py`)
- [x] Phase B: Chemistry & data (`chemistry.py`, `data.py`, `splits.py`, `download_data.py`, `prepare_data.py`)
- [x] Phase C: Baseline property prediction (`features.py`, `baseline.py`, `train_baseline.py`)
- [x] Phase D: Compact GNN (`graph.py`, `gnn.py`, `train_gnn.py`)
- [x] Phase E: Uncertainty & applicability domain (`uncertainty.py`, `calibrate.py`)
- [x] Phase F: Generative model (`tokenizer.py`, `vae.py`, `train_vae.py`, `evaluate_vae.py`)
- [x] Phase G: Inverse design & comparison (`search.py`, `discover.py`)
- [x] Phase H: Benchmark & research report (`evaluation.py`, `benchmark.py`, `reporting.py`, `report.py`)
- [x] Phase I: Results application & docs (`app.py`, `sync_artifacts.py`, `run_pipeline.py`, `README.md`, `docs/*`)

## Test Results

- `python scripts/doctor.py --config configs/smoke.yaml`: **PASSED** (Python 3.12.10, CPU, RDKit 2026.9.3, PyTorch 2.15.0, all dependencies verified).
- `python -m pytest -q`: **18 passed** in 2m31s (`test_chemistry.py`, `test_splits.py`, `test_graph.py`, `test_models.py`, `test_uncertainty.py`, `test_search.py`, `test_resume.py`, `test_pipeline.py`).

## Untested / Environment Limitations

- **CUDA / GPU**: Local environment has `cuda_available: false`; GPU execution was not tested locally.
- **Public Dataset Download & Full Research Run**: Not executed locally; ready to run in Google Colab using the commands below.

## Exact Next Commands (Google Colab)

```bash
python scripts/doctor.py --config configs/smoke.yaml --device auto
python -m pytest -q
python scripts/run_pipeline.py --config configs/smoke.yaml --workdir /content/molgenesis-smoke --device auto
python scripts/run_pipeline.py --config configs/research.yaml --workdir /content/molgenesis-work --device auto
```
