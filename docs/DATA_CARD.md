# Data Card

## Primary & Secondary Labeled Benchmarks

1. **ESOL (Delaney)** — Primary endpoint: measured aqueous solubility (`log10(mol/L)`), ~1,128 compounds.
   - Source: `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv`
2. **FreeSolv (SAMPL)** — Secondary benchmark: experimental hydration free energy (`kcal/mol`), ~642 compounds.
   - Source: `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/SAMPL.csv`
3. **Lipophilicity (ChEMBL / MoleculeNet)** — Secondary benchmark: experimental `logD` at pH 7.4, ~4,200 compounds.
   - Source: `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv`
   - Note: `logD` at pH 7.4 is **not** equivalent to RDKit calculated `logP`.

## Unlabeled Generator Corpus

- **MOSES Training Set** — Bounded subset (256 in smoke, 20,000 in research) used to train the SELFIES VAE.
  - Source: `https://media.githubusercontent.com/media/molecularsets/moses/master/data/train.csv`

## Leakage Prevention

- All SMILES are canonicalized with RDKit and filtered against `chemistry` domain rules (`domain_version: 1.0.0`).
- Duplicates are merged/checked; conflicting measurements (`std > 0.5`) are rejected and logged to `data/rejections.csv`.
- Labeled tasks are split 70/15/15 (`train`/`val`/`test`) by Murcko scaffold (with explicit `ACYCLIC::<canonical_smiles>` grouping for acyclic molecules).
- Validation is further partitioned by scaffold into `val_select` (hyperparameter/early-stopping) and `val_cal` (conformal calibration).
- Held-out `val` and `test` canonical SMILES (and scaffolds when `exclude_heldout_scaffolds_from_vae: true`) are excluded from the generator training corpus.
