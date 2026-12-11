# Phase 7 Fair Optimizer Comparison Protocol

## Why Legacy Optimizer Comparisons Were Not Apples-to-Apples
In `run_20261211_033004`, `library_screen` evaluated `1,000` unique molecules while latent-space methods evaluated `43–157` unique molecules due to repeated decodes hitting the canonical cache. Moreover, `nsga2_no_domain_filter` omitted the `+10.0` OOD offset and inflated hypervolume with 100% OOD points.

## Phase 2 Fairness Protocols
- **Protocol A (`A_equal_attempts`)**: Fixed raw proposal attempts per method/seed (`1,000` in research, `32` in smoke). Duplicate canonical SMILES count as wasted proposals (`cache_hits` tracked separately).
- **Protocol B (`B_equal_unique`)**: Fixed unique predictor calls (`250` in research, `24` in smoke), capped by an attempt guard; shortfalls are recorded explicitly (`budget_shortfall = True`) rather than hidden.
- **Shared Objective & Feasible Hypervolume**: All methods use the identical `ObjectiveContract` (`reference_point = [6.0, 1.0, 0.0]`) and `compute_feasible_hypervolume` over `pareto_feasible` points only.
