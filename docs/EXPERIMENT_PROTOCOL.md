# Experiment Protocol

1. **Fixed Scaffold Splits**: All baselines and GNN ensembles are trained and evaluated on identical `splits/{task}.csv` files.
2. **Test Set Isolation**: `test` is evaluated once after hyperparameters and early-stopping checkpoints are locked.
3. **Equal-Budget Search Comparison**: `random_latent`, `library_screen`, `nsga2_blind`, `nsga2_uncertainty`, and the `nsga2_no_domain_filter` ablation are compared under the exact same `evaluation_budget` and frozen surrogate/calibrator/VAE models.
4. **Hypervolume Reference Point**: Fixed in minimization objective space at `[6.0, 1.5, 0.0]` (`-sol_score <= 6.0`, `MW/500 <= 1.5`, `max_train_tanimoto - 1.0 <= 0.0`).
5. **Multi-Seed Reporting**: `research.yaml` runs 3 predeclared seeds (`42, 43, 44`) and reports per-seed values alongside mean and standard deviation.
