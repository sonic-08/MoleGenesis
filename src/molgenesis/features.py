"""Molecular featurization for tabular baseline models."""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem

from molgenesis.chemistry import (
    DESCRIPTOR_NAMES,
    compute_descriptors,
    compute_morgan_fingerprint,
)


def featurize_smiles_list(
    smiles_list: list[str],
    morgan_radius: int = 2,
    morgan_nbits: int = 1024,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute Morgan fingerprints and physicochemical descriptors for canonical SMILES."""
    n = len(smiles_list)
    fps = np.zeros((n, morgan_nbits), dtype=np.float32)
    descs = np.zeros((n, len(DESCRIPTOR_NAMES)), dtype=np.float32)

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Failed to parse SMILES during featurization: {smi!r}")
        fps[i] = compute_morgan_fingerprint(mol, radius=morgan_radius, nbits=morgan_nbits)
        d = compute_descriptors(mol)
        descs[i] = np.array([d[name] for name in DESCRIPTOR_NAMES], dtype=np.float32)

    schema = {
        "morgan_radius": int(morgan_radius),
        "morgan_nbits": int(morgan_nbits),
        "descriptor_names": list(DESCRIPTOR_NAMES),
        "total_dim": int(morgan_nbits + len(DESCRIPTOR_NAMES)),
    }
    return fps, descs, schema
