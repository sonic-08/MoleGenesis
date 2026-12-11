"""Phase 3-D/F: Formal risk policies (constrained, LCB-penalized, risk-budget, posthoc)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from molgenesis.phase3.provenance import dict_hash


@dataclass(frozen=True)
class RiskPolicyV3:
    version: str = "3.0.0"
    permitted_domains: tuple[str, ...] = ("supported",)
    lcb_lambda: float = 0.25
    risk_budget_max_half_width: float = 2.5

    @classmethod
    def from_configs(cls, policy_cfg: dict[str, Any], obj_cfg: dict[str, Any]) -> "RiskPolicyV3":
        app = policy_cfg.get("applicability", {})
        return cls(
            version=str(policy_cfg.get("version", "3.0.0")),
            permitted_domains=tuple(app.get("permitted_for_primary_shortlist", ["supported"])),
            lcb_lambda=float(obj_cfg.get("uncertainty_penalty_lambda", 0.25)),
            risk_budget_max_half_width=float(obj_cfg.get("risk_budget_max_half_width", 2.5)),
        )

    def policy_hash(self) -> str:
        return dict_hash(asdict(self))

    def evaluate_candidate(
        self,
        domain_status: str,
        pi_half_width: float | None,
        policy_mode: str = "constrained_supported",
    ) -> tuple[bool, str]:
        """Return (admitted, reason) under a named risk policy."""
        if policy_mode == "no_risk_filter":
            return True, "diagnostic_unfiltered"
        if domain_status not in self.permitted_domains:
            return False, f"domain_{domain_status}_excluded"
        if policy_mode == "risk_budget":
            if pi_half_width is None or pi_half_width > self.risk_budget_max_half_width:
                return False, "exceeds_uncertainty_budget"
        return True, "admitted"
