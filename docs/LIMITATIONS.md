# Scientific Limitations

1. **Hypotheses Only**: Generated molecules and predicted solubilities are computational hypotheses, not experimentally validated compounds.
2. **Domain Filters != Safety**: Structural SMARTS filters exclude a small set of reactive groups for educational screening; passing them does not imply non-toxicity, environmental safety, synthesizability, or patent novelty.
3. **Conformal Coverage Assumptions**: Split-conformal prediction intervals guarantee marginal coverage only under exchangeability. Coverage can degrade under scaffold shift and optimization-induced distribution shift during Pareto search.
4. **Surrogate vs Ground Truth**: Optimizing a learned GNN surrogate can exploit model extrapolation errors; applicability domain (Tanimoto) penalties mitigate but do not eliminate this risk.
5. **SELFIES Validity**: SELFIES guarantees valence-valid graphs, not chemically realistic, stable, or synthesizable molecules.
