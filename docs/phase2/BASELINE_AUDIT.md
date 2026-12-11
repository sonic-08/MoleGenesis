# MOLGENESIS Phase 2 — Baseline Workspace & Source Audit

**Audit Date:** 2026-12-11  
**Baseline Run ID:** `run_20261211_033004`  
**Legacy Archive Path:** `experiments/legacy/run_20261211_033004/`

## 1. File Inventory & Legacy Archive Status

All 17 package modules in `src/molgenesis/`, 14 CLI scripts in `scripts/`, 2 configs (`configs/smoke.yaml`, `configs/research.yaml`), and 8 existing test modules in `tests/` were inspected directly.

Legacy exports archived byte-for-byte from the owner's Colab execution:
- `experiments/legacy/run_20261211_033004/report.md` (present)
- `experiments/legacy/run_20261211_033004/summary.csv` (present, 15 method×seed rows)
- `experiments/legacy/run_20261211_033004/candidates.csv` (present, **70** data rows — note: `summary.csv` reports `unique_accepted=125` for `nsga2_uncertainty` seed 42, indicating the pasted text export was partial/truncated relative to the full Colab file)
- **Missing locally**: `dashboard.html`, `manifest.json`, raw Colab logs, `data/` & `splits/` CSVs, and trained `.pt`/`.joblib` checkpoints. Therefore, Phase 1 classifies prediction/calibration metrics in `report.md` as `reported_only`, while grouped optimizer stats and candidate formulas are `recomputed_from_exports`.

## 2. Confirmed Root Causes in Existing Source Code

1. **Objective Offset & Hypervolume Reference-Point Confounding (`src/molgenesis/search.py`, `src/molgenesis/evaluation.py`)**:
   - In `search.py` lines 155–158, out-of-domain molecules receive `ood_penalty = 10.0` added directly onto `f1 = -sol_score + ood_pen`. That shifts OOD `obj_solubility` into `12.0–17.8` while in-domain molecules sit around `3.6–6.7`.
   - In `evaluation.py`, `FIXED_HV_REF_POINT = [6.0, 1.5, 0.0]` filters out any point with `f1 >= 6.0`. Consequently, OOD points from `nsga2_uncertainty` and `nsga2_blind` are excluded from hypervolume, **whereas `nsga2_no_domain_filter` sets `ood_pen = 0.0`**, allowing its 100% OOD points (`f1 ~ 2.3–3.0 < 6.0`) to inflate hypervolume (`3.35–3.64`).
   - Additionally, `f3 = max_train_tanimoto - 1.0` rewards *lower* Tanimoto similarity (more novel), directly opposing the in-domain constraint (`max_train_tanimoto >= 0.30`).

2. **Apples-to-Oranges Budget Accounting (`src/molgenesis/search.py`)**:
   - `library_screen` evaluated `1,000` distinct molecules (`predictor_calls = 1000`), whereas latent search methods had repeated decodes hitting the canonical SMILES cache, making only `43–157` unique predictor calls out of `1,000` attempts.

3. **Generator Low Uniqueness 39/500 = 7.8% (`src/molgenesis/vae.py`)**:
   - `SelfiesVAE.decode_latent` (lines 94–120) uses **greedy `torch.argmax(logits, dim=-1)`** decoding, which collapses stochastic latent samples onto repeated high-probability sequences.
   - `train_vae_model` applies `kl_max_weight = 1.0` with no KL free-bits floor or token dropout, which promotes partial posterior collapse on a single-layer GRU.

4. **Compact GNN Underperformance on Small Datasets (`src/molgenesis/gnn.py` vs `src/molgenesis/baseline.py`)**:
   - `CompactGNN` uses global **mean pooling only** (discarding atom-count / molecular-size signal critical for ESOL solubility and FreeSolv hydration energy) and lacks auxiliary physicochemical descriptors, whereas Ridge/Random Forest receive 10 standardized descriptors + 2048-bit Morgan fingerprints.
   - Early stopping on ESOL uses `val_select` with only 83 molecules and `patience=12`, increasing variance on small datasets.

5. **Conformal Interval Width & Uncertainty Penalty (`src/molgenesis/uncertainty.py`, `src/molgenesis/search.py`)**:
   - `esol` conformal calibration (`n_cal=83`, `alpha=0.10`) yielded mean interval width `4.40 log10(mol/L)` (`pi_half_width` up to `4.5`).
   - In `nsga2_uncertainty`, `sol_score = pred_mean - 0.5 * pi_half_width` penalized uncertain candidates heavily (pushing even in-domain candidates above `f1 = 6.0` or worse), explaining why `nsga2_uncertainty` scored lower HV than `nsga2_blind` under the legacy `ref_point = [6.0, 1.5, 0.0]`.

## 3. Preserved Interfaces

All existing `src/molgenesis/*` modules, `scripts/*`, `configs/smoke.yaml`, `configs/research.yaml`, and `tests/test_*.py` remain intact and backward-compatible. All Phase 2 code lives under `src/molgenesis/phase2/`, `scripts/*_phase2.py`, `configs/phase2_*.yaml`, `tests/phase2/`, and `docs/phase2/`.
