"""Phase 6: Versioned formal objective contract separating raw chemistry from optimizer minimization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from molgenesis.artifacts import atomic_write_json


@dataclass(frozen=True)
class ObjectiveContract:
    """Explicit objective transformation contract for multi-objective molecular discovery."""

    contract_version: str = "2.0.0"
    preferred_mw_target: float = 280.0
    preferred_mw_range: tuple[float, float] = (120.0, 450.0)
    uncertainty_penalty_weight: float = 0.25
    reference_point: tuple[float, float, float] = (6.0, 1.0, 0.0)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "ObjectiveContract":
        obj_cfg = cfg.get("phase2", {}).get("objectives", {})
        mw_rng = obj_cfg.get("preferred_mw_range", [120.0, 450.0])
        ref = obj_cfg.get("reference_point", [6.0, 1.0, 0.0])
        return cls(
            contract_version=str(obj_cfg.get("contract_version", "2.0.0")),
            preferred_mw_target=float(obj_cfg.get("preferred_mw_target", 280.0)),
            preferred_mw_range=(float(mw_rng[0]), float(mw_rng[1])),
            uncertainty_penalty_weight=float(obj_cfg.get("uncertainty_penalty_weight", 0.25)),
            reference_point=(float(ref[0]), float(ref[1]), float(ref[2])),
        )

    def transform(
        self,
        pred_logS: float,
        uncertainty_half_width: float | None,
        mol_weight: float,
        max_train_tanimoto: float,
        domain_status: str,
        use_uncertainty_penalty: bool = True,
        penalty_weight_override: float | None = None,
    ) -> dict[str, Any]:
        """Compute clean minimization objectives WITHOUT adding OOD offset onto solubility."""
        if not (np.isfinite(pred_logS) and np.isfinite(mol_weight) and np.isfinite(max_train_tanimoto)):
            raise ValueError("Non-finite raw value passed to ObjectiveContract.transform.")

        w = (
            float(penalty_weight_override)
            if penalty_weight_override is not None
            else self.uncertainty_penalty_weight
        )
        unc = float(uncertainty_half_width) if (uncertainty_half_width is not None and np.isfinite(uncertainty_half_width)) else 0.0

        # Higher logS is better -> negate for minimization. Never add OOD offset to f1!
        effective_logS = pred_logS - (w * unc if use_uncertainty_penalty else 0.0)
        f1_solubility = -effective_logS

        # Soft preference around preferred_mw_target (0.0 at target, <1.0 within +-400 Da)
        f2_size = abs(mol_weight - self.preferred_mw_target) / 400.0

        # Novelty relative to training set: lower max_train_tanimoto -> more negative -> better under minimization
        f3_novelty = max_train_tanimoto - 1.0

        feasible = (
            domain_status != "unsupported"
            and (self.preferred_mw_range[0] <= mol_weight <= self.preferred_mw_range[1])
        )

        return {
            "f1_solubility": float(f1_solubility),
            "f2_size": float(f2_size),
            "f3_novelty": float(f3_novelty),
            "effective_logS": float(effective_logS),
            "feasible": bool(feasible),
        }

    def save(self, path: str | Path) -> Path:
        return atomic_write_json(path, asdict(self))
