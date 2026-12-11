# Phase 4 Generator Diagnosis & Redesign

## Root Cause of Legacy 39/500 (7.8%) Unique Fraction
- In legacy `src/molgenesis/vae.py`, `SelfiesVAE.decode_latent` decoded autoregressively with **greedy `argmax`**. Even across distinct latent draws `z ~ N(0, I)`, greedy decoding collapses onto a small set of high-probability sequence prefixes.
- Additionally, `kl_max_weight = 1.0` without KL free-bits or decoder word-dropout encouraged partial posterior collapse.

## Phase 2 Generator Upgrades
1. **KL Free-Bits (`kl_free_bits = 0.05`) + Lower `kl_max_weight = 0.15`**: Prevents latent dimensions from collapsing to zero KL.
2. **Decoder Word Dropout (`word_dropout = 0.15`)**: Masks random teacher-forced tokens with `<unk>` during training so the GRU decoder must use the latent vector `z`.
3. **Stochastic Nucleus Sampling (`decode_vae_with_temperature`)**: Evaluates greedy (`T=0.0`) vs stochastic (`T=0.8, 1.0, 1.2`, `top_p=0.95`) side-by-side at matched proposal budgets.
4. **Explicit Autoregressive SELFIES LM Baseline (`SelfiesAutoregressiveLM`)**: Benchmarks non-latent generative diversity vs the tuned VAE and random training-set resampling.
