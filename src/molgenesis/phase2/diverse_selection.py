"""Phase 7: Greedy MaxMin Tanimoto diversity selection on feasible Pareto candidates."""

from __future__ import annotations

import numpy as np
from rdkit import Chem

from molgenesis.chemistry import compute_morgan_fingerprint


def select_diverse_feasible(
    smiles_list: list[str],
    feasible_mask: list[bool] | np.ndarray,
    k: int,
    radius: int = 2,
    nbits: int = 1024,
) -> list[int]:
    """Return indices into smiles_list of up to k diverse feasible candidates."""
    feas_idx = [i for i, flag in enumerate(feasible_mask) if bool(flag)]
    if not feas_idx or k <= 0:
        return []
    if len(feas_idx) <= k:
        return feas_idx

    fps = []
    for i in feas_idx:
        mol = Chem.MolFromSmiles(smiles_list[i])
        fps.append(
            compute_morgan_fingerprint(mol, radius=radius, nbits=nbits) > 0
            if mol is not None
            else np.zeros(nbits, dtype=bool)
        )
    mat = np.stack(fps, axis=0)

    chosen_rel = [0]
    min_dists = np.ones(len(feas_idx), dtype=np.float64)
    for _ in range(1, k):
        last = mat[chosen_rel[-1]]
        inter = np.logical_and(mat, last).sum(axis=1).astype(np.float64)
        union = np.logical_or(mat, last).sum(axis=1).astype(np.float64)
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        min_dists = np.minimum(min_dists, 1.0 - sim)
        for idx in chosen_rel:
            min_dists[idx] = -1.0
        nxt = int(np.argmax(min_dists))
        if min_dists[nxt] < 0:
            break
        chosen_rel.append(nxt)

    return [feas_idx[r] for r in chosen_rel]
