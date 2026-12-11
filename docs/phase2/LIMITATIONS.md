# Phase 2 Scientific Limitations

1. **Hypotheses Only**: All generated structures and predicted properties are computational hypotheses (Tier 0–2); Tier 4 experimental lab validation is never claimed without external laboratory records.
2. **Domain Filters Are Not Safety Proofs**: RDKit SMARTS and descriptor filters screen ordinary small organic molecules for educational benchmarking and do not establish non-toxicity, environmental safety, synthesizability, or patent novelty.
3. **Conformal Coverage Assumptions**: Split-conformal intervals guarantee marginal coverage only under exchangeability. Coverage can degrade under scaffold shift and optimization-induced distribution shift during Pareto search.
4. **Cross-Model Consistency Is Computational**: Tier 1 agreement across Ridge, Random Forest, and Phase2GNN reduces single-model extrapolation risk but does not constitute independent experimental validation.
5. **Small-Dataset Statistical Power**: With 3 predeclared seeds, optimizer comparisons report mean, standard deviation, and per-seed trajectories rather than claiming formal statistical significance.
