# Phase 3 Limitations and Claims Policy

## Permitted Claims (After Corresponding Execution)
- "We implemented a reproducible, checkpoint-resumable surrogate-based prioritization pipeline with decoupled `E0`–`E4` evidence tracking."
- "On the scaffold-disjoint ESOL/FreeSolv/Lipophilicity splits, reproduced test metrics matched frozen checkpoints within floating-point tolerance."
- "Paired-seed optimizer benchmarks under equal proposal and equal unique predictor call budgets showed [actual observed hypervolume and yield]."

## Prohibited Claims Without External Evidence
- Claiming novel chemical discovery solely because `source_dataset_overlap == none` or `NOT_FOUND_AT_LOOKUP`.
- Claiming safety, non-toxicity, environmental friendliness, or synthesizability from RDKit domain filters.
- Claiming 90% conformal coverage holds on optimization-selected generated molecules.
- Counting `esol_train` matches (`validation_independence == training_overlap`) as blind validation.
