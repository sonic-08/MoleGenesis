# Phase 2 Scientific Protocol

1. **Test Set Isolation**: Held-out `test` splits are never accessed during hyperparameter tuning, model selection, scaler fitting, vocabulary construction, threshold selection, or conformal calibration.
2. **Validation Role Separation**: `val_select` is used exclusively for hyperparameter tuning and early stopping; `val_cal` is reserved exclusively for split-conformal calibration. When datasets are small (`val_select` empty), hyperparameter tuning uses training-only cross-validation.
3. **Task Unit Integrity**: ESOL (`log10(mol/L)`), FreeSolv (`kcal/mol`), and Lipophilicity (`logD pH 7.4`) are evaluated and reported in their native units; metrics are never pooled across incompatible units.
4. **Honest Model Selection**: Classical baselines (`train_mean`, `train_median`, `ridge`, `random_forest`) and tuned `CompactGNN` ensembles are compared on identical splits. Selection uses `val_mae` (`val_select` or train CV); if a classical baseline outperforms the GNN, the classical champion is retained and reported transparently.
5. **Fair Search Protocols**: Optimization methods are benchmarked under fixed objective contracts and multiple explicit budgets (equal proposal attempts, equal unique predictor calls, and equal feasible in-domain candidates).
