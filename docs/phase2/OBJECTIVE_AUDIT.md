# Phase 6 Objective & Hypervolume Audit (`OBJECTIVE_AUDIT.md`)

## 1. Legacy Objective Confounding Confirmed (`run_20261211_033004`)
Inspecting `src/molgenesis/search.py` and `src/molgenesis/evaluation.py` confirmed why `obj_solubility` in `candidates.csv` ranged from `12.0` to `17.8` while `pred_solubility` was negative, and why `nsga2_no_domain_filter` achieved artificially inflated hypervolume (`3.35–3.64`):
1. Legacy formula: `f1 = -(pred_solubility - 0.5 * pi_half_width) + (0.0 if in_domain else 10.0)`.
2. Legacy `FIXED_HV_REF_POINT = [6.0, 1.5, 0.0]` rejected any point with `f1 >= 6.0`.
3. Thus, OOD candidates from `nsga2_uncertainty` and `nsga2_blind` received `+10.0`, pushing `f1 > 12.0` and excluding them from HV, while `nsga2_no_domain_filter` skipped `+10.0`, allowing its 100% OOD points (`f1 ~ 2.3–3.0 < 6.0`) to dominate the legacy hypervolume calculation.

## 2. Phase 2 Objective Contract (`contract_version: 2.0.0`)
- **Raw values preserved separately**: `pred_logS` (`log10 mol/L`), `mol_weight` (`Da`), `max_train_tanimoto` (`[0, 1]`).
- **Minimization objectives (no OOD offset added to `f1`)**:
  - `f1_solubility = -(pred_logS - w * pi_half_width)` (higher predicted logS = lower `f1`)
  - `f2_size = |mol_weight - 280.0| / 400.0` (soft target around `280 Da`, preventing collapse to trivial fragments)
  - `f3_novelty = max_train_tanimoto - 1.0` (lower = more novel)
- **Feasibility constraint**: `pareto_feasible = (domain_status != "unsupported") and (120 <= mol_weight <= 450)`.
- **Shared fixed reference point**: `[6.0, 1.0, 0.0]`.
- **Feasible-only hypervolume**: `compute_feasible_hypervolume` strictly filters by `pareto_feasible` before computing `HV`, preventing OOD ablations from inflating hypervolume.
