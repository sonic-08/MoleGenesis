# Phase 3 Uncertainty Contract

1. **`pred_std`**: Empirical standard deviation across independently seeded `Phase2GNN` ensemble members (`ddof=0`). Represents epistemic model dispersion, NOT calibrated error probability.
2. **`cross_model_std`**: Standard deviation across Ridge, Random Forest, and `Phase2GNN` point predictions.
3. **`interval_lower` / `interval_upper`**: Split-conformal regression interval fit exclusively on `val_cal` residuals (`k = ceil((n+1)*(1-alpha))`), either constant-width or scaled by `max(pred_std, spread_floor)`.
4. **Selection-Shift Caveat**: Marginal conformal coverage holds only under exchangeability between calibration and test molecules. Coverage is **not** guaranteed on optimized generated molecules (`NOT_VALIDATED_UNDER_SELECTION`).
5. **`domain_similarity` / `domain_status`**: Maximum Morgan Tanimoto similarity (`radius=2`) to ESOL training molecules plus MW (`[50, 600] Da`) and cLogP (`[-3, 6]`) bounds: `supported` (`>= 0.30`), `borderline` (`[0.22, 0.30)`), `unsupported` (`< 0.22` or descriptor out of bounds).
