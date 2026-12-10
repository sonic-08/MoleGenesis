# Model Card

## 1. Tabular Baselines (`baseline.py`)
- **Models**: Train-Mean (`DummyRegressor`), Ridge Regression, Random Forest.
- **Features**: Binary Morgan fingerprints (`radius=2`) + 10 standardized physicochemical descriptors.
- **Scaling**: `StandardScaler` fit on `train` descriptors only.

## 2. Compact GNN Ensemble (`gnn.py`)
- **Architecture**: Plain-PyTorch edge-conditioned message-passing neural network (`CompactGNN`) using `index_add_` (no PyG compiled extensions).
- **Inputs**: 42-dim atom features + 12-dim bidirectional bond features with explicit unknown buckets.
- **Training**: Target standardization fit on `train` only, AdamW, Huber/MSE loss, gradient clipping, early stopping on `val_select`, `ensemble_size` independently seeded members.

## 3. Conformal Calibrator (`uncertainty.py`)
- **Method**: Split-conformal regression intervals fit on `val_cal` residuals, optionally normalized by ensemble spread with a positive floor (`spread_floor`).
- **Caveat**: Coverage guarantees are marginal under exchangeability and do **not** hold under scaffold shift or optimization-induced selection.

## 4. SELFIES VAE (`vae.py`)
- **Architecture**: GRU encoder -> Gaussian latent space (`latent_dim`) -> GRU decoder with KL warmup.
- **Validation**: Every decoded SELFIES string is validated by RDKit and checked against the chemical domain before scoring.
