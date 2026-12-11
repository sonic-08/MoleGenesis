"""Phase 7-8: Frozen predictor evaluator with explicit proposal/unique/feasible budget accounting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from rdkit import Chem

from molgenesis.artifacts import sha256_file
from molgenesis.chemistry import check_molecule, compute_descriptors
from molgenesis.features import featurize_smiles_list
from molgenesis.gnn import TargetScaler
from molgenesis.graph import smiles_to_graph
from molgenesis.phase2.domain import ApplicabilityDomainPolicy
from molgenesis.phase2.objective_contract import ObjectiveContract
from molgenesis.phase2.pareto import compute_feasible_hypervolume
from molgenesis.phase2.prediction_metrics import Phase2GNN, _compute_desc_matrix, predict_phase2_gnn
from molgenesis.uncertainty import ConformalCalibrator


class Phase2CandidateEvaluator:
    """Evaluates molecules with frozen Phase 2 champion + domain policy + objective contract."""

    def __init__(
        self,
        task: str,
        predictor_summary: dict[str, Any],
        phase2_dir: Path,
        calibrator: ConformalCalibrator,
        domain_policy: ApplicabilityDomainPolicy,
        contract: ObjectiveContract,
        known_smiles_sources: dict[str, str],
        cfg: dict[str, Any],
        device: torch.device,
        use_uncertainty_penalty: bool = True,
        apply_domain_constraint: bool = True,
        penalty_weight_override: float | None = None,
        protocol: str = "A_equal_attempts",
        budget_limit: int = 1000,
    ) -> None:
        self.task = task
        self.predictor_summary = predictor_summary
        self.champion_name = str(predictor_summary["champion_model"])
        self.calibrator = calibrator
        self.domain_policy = domain_policy
        self.contract = contract
        self.known_smiles_sources = known_smiles_sources
        self.cfg = cfg
        self.chem_cfg = cfg["chemistry"]
        self.device = device
        self.use_uncertainty_penalty = bool(use_uncertainty_penalty)
        self.apply_domain_constraint = bool(apply_domain_constraint)
        self.penalty_weight_override = penalty_weight_override
        self.protocol = protocol
        self.budget_limit = int(budget_limit)

        self.radius = int(cfg["features"]["morgan_radius"])
        self.nbits = int(cfg["features"]["morgan_nbits"])

        bundle_p = phase2_dir / "checkpoints" / task / "phase2_classical" / "classical_bundle.joblib"
        self.classical_bundle = joblib.load(bundle_p)
        self.predictor_hash = sha256_file(bundle_p)[:16]

        self.gnn_models: list[tuple[Phase2GNN, TargetScaler]] = []
        for cp in predictor_summary.get("gnn_member_checkpoints", []):
            ckpt = torch.load(cp, map_location=device, weights_only=False)
            mdl = Phase2GNN(**ckpt["arch"]).to(device)
            mdl.load_state_dict(ckpt["model_state_dict"])
            mdl.eval()
            sc = TargetScaler.from_state_dict(ckpt["target_scaler"])
            self.gnn_models.append((mdl, sc))
            if self.champion_name == "phase2_gnn_ensemble":
                self.predictor_hash = sha256_file(cp)[:16]

        self.attempted_proposals = 0
        self.cache_hits = 0
        self.unique_predictor_calls = 0
        self.feasible_count = 0
        self.cache: dict[str, dict[str, Any]] = {}
        self.records: list[dict[str, Any]] = []
        self.rejection_counts: dict[str, int] = {}
        self.hv_trajectory: list[dict[str, Any]] = []

    def budget_exhausted(self) -> bool:
        if self.protocol == "A_equal_attempts":
            return self.attempted_proposals >= self.budget_limit
        if self.protocol == "B_equal_unique":
            return self.unique_predictor_calls >= self.budget_limit
        if self.protocol == "C_equal_feasible":
            return self.feasible_count >= self.budget_limit
        return self.attempted_proposals >= self.budget_limit

    def _reject(self, reason: str) -> None:
        self.rejection_counts[reason] = self.rejection_counts.get(reason, 0) + 1

    def evaluate_smiles(self, raw_smiles: str | None) -> tuple[np.ndarray, dict[str, Any] | None]:
        """Evaluate one SMILES under the active budget protocol."""
        self.attempted_proposals += 1
        infeasible_vec = np.array([1e3, 1e3, 1e3], dtype=np.float64)

        if raw_smiles is None:
            self._reject("invalid_decode")
            return infeasible_vec, None

        chk = check_molecule(raw_smiles, self.chem_cfg)
        if not chk.accepted or chk.canonical_smiles is None or chk.scaffold_id is None:
            self._reject(chk.reason or "chemistry_rejected")
            return infeasible_vec, None

        can_smi = chk.canonical_smiles
        if can_smi in self.cache:
            self.cache_hits += 1
            rec = self.cache[can_smi]
            return np.array(rec["_opt_vec"], dtype=np.float64), rec

        # New unique canonical structure -> call predictor
        self.unique_predictor_calls += 1
        mol = Chem.MolFromSmiles(can_smi)
        assert mol is not None
        desc = compute_descriptors(mol)
        domain = self.domain_policy.assess_smiles(can_smi)

        fp, desc_arr, _ = featurize_smiles_list([can_smi], morgan_radius=self.radius, morgan_nbits=self.nbits)
        desc_s = self.classical_bundle["desc_scaler"].transform(desc_arr).astype(np.float32)
        X_tab = np.hstack([fp, desc_s]).astype(np.float32)

        pred_ridge = float(self.classical_bundle["models"]["ridge"].predict(X_tab)[0])
        pred_rf = float(self.classical_bundle["models"]["random_forest"].predict(X_tab)[0])

        gnn_preds = []
        if self.gnn_models:
            g = smiles_to_graph(can_smi)
            for mdl, sc in self.gnn_models:
                gnn_preds.append(float(predict_phase2_gnn(mdl, sc, [g], desc_s, self.device, batch_size=1)[0]))
        pred_gnn_mean = float(np.mean(gnn_preds)) if gnn_preds else pred_rf
        pred_std = float(np.std(gnn_preds, ddof=0)) if len(gnn_preds) > 1 else 0.0

        if self.champion_name == "phase2_gnn_ensemble":
            pred_logS = pred_gnn_mean
        elif self.champion_name == "ridge":
            pred_logS = pred_ridge
        else:
            pred_logS = pred_rf

        lo, hi, hw = self.calibrator.predict_interval(np.array([pred_logS]), np.array([pred_std]))
        pi_lo = float(lo[0]) if np.isfinite(lo[0]) else None
        pi_hi = float(hi[0]) if np.isfinite(hi[0]) else None
        pi_hw = float(hw[0]) if np.isfinite(hw[0]) else None

        tr_obj = self.contract.transform(
            pred_logS=pred_logS,
            uncertainty_half_width=pi_hw,
            mol_weight=desc["mol_weight"],
            max_train_tanimoto=domain.similarity,
            domain_status=domain.status,
            use_uncertainty_penalty=self.use_uncertainty_penalty,
            penalty_weight_override=self.penalty_weight_override,
        )

        feasible = tr_obj["feasible"] if self.apply_domain_constraint else (
            self.contract.preferred_mw_range[0] <= desc["mol_weight"] <= self.contract.preferred_mw_range[1]
        )
        if tr_obj["feasible"]:
            self.feasible_count += 1

        # Optimizer receives clean objective vector; infeasible points penalized gently outside ref_point
        if feasible:
            opt_vec = [tr_obj["f1_solubility"], tr_obj["f2_size"], tr_obj["f3_novelty"]]
        else:
            opt_vec = [tr_obj["f1_solubility"] + 20.0, tr_obj["f2_size"] + 20.0, tr_obj["f3_novelty"] + 20.0]

        overlap_src = self.known_smiles_sources.get(can_smi, "none")
        warnings_list = []
        if domain.status == "unsupported":
            warnings_list.append("OUT_OF_DOMAIN_ABSTAIN_RECOMMENDED")
        elif domain.status == "borderline":
            warnings_list.append("BORDERLINE_APPLICABILITY_DOMAIN")
        if not self.calibrator.available:
            warnings_list.append("CONFORMAL_INTERVAL_UNAVAILABLE")

        rec = {
            "canonical_smiles": can_smi,
            "scaffold_id": chk.scaffold_id,
            "source_dataset_overlap": overlap_src,
            "pred_logS": pred_logS,
            "pred_solubility": pred_logS,
            "pred_logS_unit": "log10(mol/L)",
            "pred_unit": "log10(mol/L)",
            "predictor_model_hash": self.predictor_hash,
            "pred_ridge": pred_ridge,
            "pred_rf": pred_rf,
            "pred_gnn": pred_gnn_mean,
            "pred_std": pred_std,
            "interval_lower": pi_lo,
            "interval_upper": pi_hi,
            "pi_lower": pi_lo,
            "pi_upper": pi_hi,
            "pi_half_width": pi_hw,
            "interval_available": self.calibrator.available,
            "mol_weight": desc["mol_weight"],
            "clogp": desc["clogp"],
            "tpsa": desc["tpsa"],
            "domain_status": domain.status,
            "domain_similarity": domain.similarity,
            "max_train_tanimoto": domain.similarity,
            "domain_reason": domain.reason,
            "in_domain": domain.status != "unsupported",
            "novel_vs_dataset": overlap_src == "none",
            "pareto_feasible": bool(tr_obj["feasible"]),
            "obj_solubility": tr_obj["f1_solubility"],
            "obj_size": tr_obj["f2_size"],
            "obj_novelty": tr_obj["f3_novelty"],
            "warnings": ";".join(warnings_list),
            "_opt_vec": opt_vec,
        }
        self.cache[can_smi] = rec
        self.records.append(rec)

        if self.unique_predictor_calls in (10, 25, 50, 100, 150, 200, 250, 500, 1000):
            objs = np.array([[r["obj_solubility"], r["obj_size"], r["obj_novelty"]] for r in self.records], dtype=np.float64)
            fmask = np.array([r["pareto_feasible"] for r in self.records], dtype=bool)
            hv = compute_feasible_hypervolume(objs, fmask, self.contract.reference_point)
            self.hv_trajectory.append(
                {
                    "unique_predictor_calls": self.unique_predictor_calls,
                    "attempted_proposals": self.attempted_proposals,
                    "feasible_count": self.feasible_count,
                    "feasible_hypervolume": hv,
                }
            )

        return np.array(opt_vec, dtype=np.float64), rec
