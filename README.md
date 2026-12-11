# MOLGENESIS

Resource-efficient, uncertainty-aware inverse molecular design research platform.

> **Scope & Safety Notice:** MOLGENESIS is an educational and research platform for ordinary small-molecule physicochemical screening (primary endpoint: aqueous solubility `ESOL`). All generated structures and predictions are **unverified computational hypotheses**. Domain filters do not prove safety, non-toxicity, synthesizability, or patent novelty.

## Repository Layout

- `configs/`: `smoke.yaml` (fast plumbing verification) and `research.yaml` (full benchmarks).
- `src/molgenesis/`: Core scientific Python package (chemistry, scaffold splits, baselines, plain-PyTorch GNN ensemble, conformal uncertainty, SELFIES VAE, NSGA-II Pareto search, benchmarking, reporting).
- `scripts/`: Standalone CLI entrypoints (`doctor.py`, `download_data.py`, `prepare_data.py`, `train_baseline.py`, `train_gnn.py`, `calibrate.py`, `train_vae.py`, `evaluate_vae.py`, `discover.py`, `benchmark.py`, `report.py`, `run_pipeline.py`, `sync_artifacts.py`, `app.py`).
- `tests/`: CPU-capable unit and end-to-end integration tests (`pytest -q`).
- `docs/`: Data card, model card, experiment protocol, Colab guide, and limitations.

## Quickstart

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python scripts/doctor.py
python -m pytest -q
```

Run the full pipeline (smoke or research):

```bash
python scripts/run_pipeline.py --config configs/smoke.yaml --workdir ./molgenesis-smoke --device auto
```

## CLI Reference

Every script supports `--help` and returns nonzero on failure:

- `python scripts/doctor.py [--config PATH] [--workdir DIR] [--device auto|cpu|cuda]`
- `python scripts/download_data.py --config PATH --workdir DIR [--overwrite]`
- `python scripts/prepare_data.py --config PATH --workdir DIR [--seed INT]`
- `python scripts/train_baseline.py --config PATH --workdir DIR [--seed INT] [--task NAME]`
- `python scripts/train_gnn.py --config PATH --workdir DIR [--seed INT] [--device auto|cpu|cuda] [--task NAME] [--resume]`
- `python scripts/calibrate.py --config PATH --workdir DIR [--seed INT] [--device auto|cpu|cuda] [--task NAME]`
- `python scripts/train_vae.py --config PATH --workdir DIR [--seed INT] [--device auto|cpu|cuda] [--resume]`
- `python scripts/evaluate_vae.py --config PATH --workdir DIR [--seed INT] [--device auto|cpu|cuda]`
- `python scripts/discover.py --config PATH --workdir DIR [--seed INT] [--device auto|cpu|cuda] [--method NAME]`
- `python scripts/benchmark.py --config PATH --workdir DIR [--seed INT] [--device auto|cpu|cuda]`
- `python scripts/report.py --config PATH --workdir DIR`
- `python scripts/app.py --config PATH --workdir DIR [--export-html] [--serve]`
- `python scripts/sync_artifacts.py --source DIR --destination DIR [--restore]`
- `python scripts/run_pipeline.py --config PATH --workdir DIR [--device auto|cpu|cuda] [--seed INT] [--resume] [--from-stage STAGE] [--to-stage STAGE]`

## Phase 2 Research Upgrade

All Phase 1 code and historical exports (`experiments/legacy/run_20261211_033004/`) are preserved. Phase 2 adds:
- `configs/phase2_smoke.yaml`, `configs/phase2_research.yaml`, `configs/phase2_ablation.yaml`
- `scripts/audit_phase2.py`, `scripts/tune_predictors_phase2.py`, `scripts/evaluate_predictors_phase2.py`, `scripts/train_generator_phase2.py`, `scripts/diagnose_generator_phase2.py`, `scripts/calibrate_phase2.py`, `scripts/benchmark_search_phase2.py`, `scripts/evaluate_candidates_phase2.py`, `scripts/verify_candidates_phase2.py`, `scripts/ablate_phase2.py`, `scripts/build_report_phase2.py`, `scripts/build_dashboard_phase2.py`, `scripts/run_phase2.py`
- Run the complete Phase 2 pipeline:
  ```bash
  python scripts/run_phase2.py --config configs/phase2_smoke.yaml --workdir ./molgenesis-p2-smoke --device auto
  python scripts/run_phase2.py --config configs/phase2_research.yaml --workdir ./molgenesis-p2-work --device auto
  ```
- See [COLAB_RUNBOOK.md](docs/phase2/COLAB_RUNBOOK.md) for Colab launch, resume, and offline `dashboard_phase2.html` export instructions.

## Phase 3 Verification & Evidence-Gated Prioritization

Phase 3 adds non-destructive verification, split/identity auditing, supported-only Pareto ranking, paired-seed search protocols, optional PubChem identity lookup, and an offline 7-tab evidence dashboard (`dashboard_phase3.html`):
- Configs: `configs/phase3/{smoke,standard,research,hypotheses,objectives_v3,candidate_policy_v3,benchmark_v3,external_validation}.yaml`
- Scripts: `scripts/phase3/*.py` (`doctor.py`, `freeze_phase2.py`, `audit_data.py`, `audit_candidates.py`, `audit_objectives.py`, `reproduce_predictors.py`, `calibration_study.py`, `benchmark_optimizers.py`, `sensitivity_study.py`, `shortlist.py`, `lookup_external.py`, `validate_references.py`, `generate_research_report.py`, `make_dashboard.py`, `test_release.py`, `run_phase3.py`)
- Release verification:
  ```bash
  python scripts/phase3/test_release.py --config configs/phase3/smoke.yaml --output-dir experiments/phase3/release/smoke
  ```
- See [COLAB_EXECUTION.md](docs/phase3/COLAB_EXECUTION.md) for full Colab commands.

## Beginner Glossary

- **Atom & Bond**: The nodes (chemical elements like C, N, O) and edges (single, double, aromatic connections) of a molecule.
- **Graph**: A mathematical representation of atoms as nodes and bonds as edges used by Graph Neural Networks (GNNs).
- **SMILES**: A compact text string representing a molecule's 2D structure (e.g., `CCO` for ethanol).
- **SELFIES**: Self-Referencing Embedded Strings, a robust molecular string representation where every sequence of tokens decodes to a syntactically valid valence graph (though not necessarily a realistic or stable chemical).
- **Scaffold**: The core ring system of a molecule (Murcko scaffold). Grouping by scaffold prevents near-identical analogs from leaking between train and test splits.
- **Fingerprint**: A fixed-length binary vector (e.g., Morgan / circular fingerprint) encoding local atomic neighborhoods for similarity comparison.
- **Solubility (ESOL)**: Measured aqueous solubility in `log10(mol/L)` — higher values mean more soluble in water.
- **Latent Space**: A continuous low-dimensional vector space learned by the VAE where nearby vectors decode to structurally related molecules.
- **Calibration (Conformal Prediction)**: Using held-out validation errors to turn point predictions into finite-sample prediction intervals under exchangeability.
- **Pareto Front**: The set of non-dominated candidates where improving one objective (e.g., solubility) requires trading off another (e.g., molecular weight or novelty).
- **Out-of-Domain (OOD)**: A molecule dissimilar to the training set (low max Tanimoto similarity), where model predictions and intervals are unreliable.
