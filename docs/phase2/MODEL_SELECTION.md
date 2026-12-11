# Phase 3 Model Selection & Predictor Diagnosis

## Root Causes Diagnosed in Legacy `CompactGNN`
1. `CompactGNN` used **global mean pooling only**, discarding molecular-size/extensive signal.
2. `CompactGNN` received only atomic/bond graph features without standardized RDKit physicochemical descriptors, whereas `ridge` and `random_forest` received 10 standardized descriptors + 2048-bit Morgan fingerprints.

## Phase 2 Upgrades (`Phase2GNN`)
- **Readout**: `mean_sum` concatenation (`mean_pool` + `0.1 * sum_pool`) preserves both intensive and extensive graph signals.
- **Descriptor Fusion**: Optional standardized 10-descriptor branch fit strictly on `train`.
- **Debug Contract**: `run_gnn_debug_checks` asserts single-vs-batch consistency, atom-permutation invariance, finite gradients, and tiny-batch overfitting before training.
- **Honest Validation Selection**: Each task compares `ridge`, `random_forest`, and tuned `phase2_gnn_ensemble` by validation MAE (`val_select` or 3-fold train CV) and promotes the true validation champion—retaining classical models if they beat the GNN on small datasets.
