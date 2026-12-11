"""Phase 5: Auditable 3-state applicability domain policy (supported, borderline, unsupported)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem

from molgenesis.chemistry import (
    compute_descriptors,
    compute_morgan_fingerprint,
    max_tanimoto_similarity,
)


@dataclass(frozen=True)
class DomainAssessment:
    status: str  # "supported" | "borderline" | "unsupported"
    similarity: float
    reason: str


class ApplicabilityDomainPolicy:
    """3-state applicability domain combining Tanimoto similarity and descriptor bounds."""

    def __init__(
        self,
        train_smiles: list[str],
        supported_similarity: float = 0.30,
        borderline_similarity: float = 0.22,
        mw_range: tuple[float, float] = (50.0, 600.0),
        clogp_range: tuple[float, float] = (-3.0, 6.0),
        radius: int = 2,
        nbits: int = 1024,
    ) -> None:
        self.supported_similarity = float(supported_similarity)
        self.borderline_similarity = float(borderline_similarity)
        self.mw_range = (float(mw_range[0]), float(mw_range[1]))
        self.clogp_range = (float(clogp_range[0]), float(clogp_range[1]))
        self.radius = int(radius)
        self.nbits = int(nbits)

        fps = []
        for smi in train_smiles:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                fps.append(compute_morgan_fingerprint(mol, radius=self.radius, nbits=self.nbits))
        self.train_fps = np.stack(fps, axis=0) if fps else np.zeros((0, self.nbits), dtype=np.float32)

    @classmethod
    def from_config(cls, train_smiles: list[str], cfg: dict[str, Any]) -> "ApplicabilityDomainPolicy":
        cal_cfg = cfg.get("phase2", {}).get("calibration", {})
        feat_cfg = cfg.get("features", {})
        return cls(
            train_smiles=train_smiles,
            supported_similarity=float(cal_cfg.get("supported_similarity", 0.30)),
            borderline_similarity=float(cal_cfg.get("borderline_similarity", 0.22)),
            mw_range=tuple(cal_cfg.get("mw_range", [50.0, 600.0])),
            clogp_range=tuple(cal_cfg.get("clogp_range", [-3.0, 6.0])),
            radius=int(feat_cfg.get("morgan_radius", 2)),
            nbits=int(feat_cfg.get("morgan_nbits", 1024)),
        )

    def assess_smiles(self, smiles: str) -> DomainAssessment:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return DomainAssessment("unsupported", 0.0, "invalid_smiles")
        desc = compute_descriptors(mol)
        mw = desc["mol_weight"]
        clogp = desc["clogp"]
        fp = compute_morgan_fingerprint(mol, radius=self.radius, nbits=self.nbits)
        sim = max_tanimoto_similarity(fp, self.train_fps)

        if mw < self.mw_range[0] or mw > self.mw_range[1]:
            return DomainAssessment("unsupported", sim, f"mw_out_of_domain:{mw:.1f}")
        if clogp < self.clogp_range[0] or clogp > self.clogp_range[1]:
            return DomainAssessment("unsupported", sim, f"clogp_out_of_domain:{clogp:.2f}")
        if sim < self.borderline_similarity:
            return DomainAssessment("unsupported", sim, f"low_similarity:{sim:.3f}")
        if sim < self.supported_similarity:
            return DomainAssessment("borderline", sim, f"borderline_similarity:{sim:.3f}")
        return DomainAssessment("supported", sim, "within_domain")

    def assess_batch(self, smiles_list: list[str]) -> list[DomainAssessment]:
        return [self.assess_smiles(s) for s in smiles_list]
