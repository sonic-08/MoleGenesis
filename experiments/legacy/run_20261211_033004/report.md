# MOLGENESIS Research Report

- **Profile**: `research`
- **Run ID**: `run_20261211_033004`
- **Primary Task**: `esol`
- **Seed**: `42`

## 1. Dataset & Leakage Audit

- **esol**: dedup=1107, splits={'train': 775, 'val': 166, 'test': 166}, leakage=False
- **freesolv**: dedup=628, splits={'train': 440, 'val': 94, 'test': 94}, leakage=False
- **lipophilicity**: dedup=4189, splits={'train': 2932, 'val': 629, 'test': 628}, leakage=False
- **generator (MOSES)**: count=20000, excluded_smiles=20, excluded_scaffolds=1901

## 2. Property Prediction Comparison (Scaffold Test Split)

| Task | Model | N | MAE | RMSE | R2 |
|---|---|---:|---:|---:|---:|
| esol | train_mean | 166 | 1.6613 | 2.0595 | -0.0035 |
| esol | ridge | 166 | 0.6512 | 0.8574 | 0.8261 |
| esol | random_forest | 166 | 0.5314 | 0.7375 | 0.8713 |
| esol | gnn_ensemble | 166 | 0.7587 | 0.9793 | 0.7731 |
| freesolv | train_mean | 94 | 2.6689 | 3.6132 | -0.0201 |
| freesolv | ridge | 94 | 0.9622 | 1.4762 | 0.8297 |
| freesolv | random_forest | 94 | 0.9259 | 1.5957 | 0.8010 |
| freesolv | gnn_ensemble | 94 | 1.0478 | 1.7210 | 0.7686 |
| lipophilicity | train_mean | 628 | 0.9372 | 1.1750 | -0.0026 |
| lipophilicity | ridge | 628 | 0.6327 | 0.8671 | 0.4540 |
| lipophilicity | random_forest | 628 | 0.6323 | 0.8232 | 0.5079 |
| lipophilicity | gnn_ensemble | 628 | 0.5520 | 0.7886 | 0.5483 |

## 3. Uncertainty Calibration & Applicability Domain

- Conformal available: `True` (n_cal=83, reason=None)
- Nominal coverage: `0.9`, Observed test coverage: `0.8975903614457831`
- Mean interval width: `4.399181003136522`

## 4. SELFIES VAE Generation

- Samples: 500, Valid: 500, Accepted: 500, Unique accepted: 39, Novel: 38

## 5. Search Method Benchmark

| method | seed | attempted_evals | unique_accepted | pareto_count | hypervolume | wall_time_sec |
|---|---|---|---|---|---|---|
| random_latent | 42 | 1000 | 43 | 11 | 1.7128 | 3.0540 |
| random_latent | 43 | 1000 | 48 | 8 | 1.7128 | 3.2870 |
| random_latent | 44 | 1000 | 49 | 10 | 1.9335 | 2.7300 |
| library_screen | 42 | 1000 | 1000 | 28 | 3.1179 | 11.8010 |
| library_screen | 43 | 1000 | 1000 | 45 | 3.4367 | 11.7780 |
| library_screen | 44 | 1000 | 1000 | 44 | 3.3561 | 11.8410 |
| nsga2_blind | 42 | 1000 | 140 | 20 | 1.9629 | 3.8350 |
| nsga2_blind | 43 | 1000 | 128 | 27 | 2.0029 | 3.8820 |
| nsga2_blind | 44 | 1000 | 112 | 23 | 2.0300 | 4.4050 |
| nsga2_uncertainty | 42 | 1000 | 125 | 20 | 1.6172 | 3.6760 |
| nsga2_uncertainty | 43 | 1000 | 133 | 20 | 1.5658 | 3.8310 |
| nsga2_uncertainty | 44 | 1000 | 120 | 17 | 2.0030 | 4.4350 |
| nsga2_no_domain_filter | 42 | 1000 | 155 | 18 | 3.6392 | 3.6610 |
| nsga2_no_domain_filter | 43 | 1000 | 157 | 15 | 3.5590 | 3.7400 |
| nsga2_no_domain_filter | 44 | 1000 | 100 | 8 | 3.3508 | 3.2370 |

## 6. Scientific Limitations & Scope

- Generated candidates are unverified computational hypotheses, not experimentally validated molecules.
- Conformal coverage holds marginally under exchangeability and is NOT guaranteed under scaffold shift or optimization-induced selection.
- Structural domain filters do not prove safety, non-toxicity, synthesizability, or patent novelty.
