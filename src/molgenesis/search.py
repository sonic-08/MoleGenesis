"""Budgeted multi-objective Pareto search for uncertainty-aware molecular discovery."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from rdkit import Chem

from molgenesis.chemistry import (
    check_molecule,
    compute_descriptors,
    compute_morgan_fingerprint,
    max_tanimoto_similarity,
)
from molgenesis.gnn import load_gnn_member, predict_gnn_model
from molgenesis.graph import mol_to_graph
from molgenesis.tokenizer import SelfiesTokenizer
from molgenesis.uncertainty import ConformalCalibrator
from molgenesis.vae import SelfiesVAE


def pareto_non_dominated_indices(objectives: np.ndarray) -> list[int]:
    """Return sorted indices of non-dominated rows under minimization."""
    if len(objectives) == 0:
        return []
    n = objectives.shape[0]
    is_dom = np.zeros(n, dtype=bool)
    for i in range(n):
        if is_dom[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if np.all(objectives[j] <= objectives[i]) and np.any(objectives[j] < objectives[i]):
                is_dom[i] = True
                break
    return [int(i) for i in range(n) if not is_dom[i]]


def select_diverse_subset(smiles_list: list[str], k: int, radius: int = 2, nbits: int = 1024) -> list[int]:
    """Greedy MaxMin Tanimoto diversity selection returning indices."""
    n = len(smiles_list)
    if n == 0 or k <= 0:
        return []
    if n <= k:
        return list(range(n))

    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        fps.append(compute_morgan_fingerprint(mol, radius=radius, nbits=nbits) > 0 if mol else np.zeros(nbits, dtype=bool))
    mat = np.stack(fps, axis=0)

    selected = [0]
    min_dists = np.ones(n, dtype=np.float64)
    for _ in range(1, k):
        last = mat[selected[-1]]
        inter = np.logical_and(mat, last).sum(axis=1).astype(np.float64)
        union = np.logical_or(mat, last).sum(axis=1).astype(np.float64)
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        dist = 1.0 - sim
        min_dists = np.minimum(min_dists, dist)
        for idx in selected:
            min_dists[idx] = -1.0
        next_idx = int(np.argmax(min_dists))
        if min_dists[next_idx] < 0:
            break
        selected.append(next_idx)
    return selected


class CandidateEvaluator:
    """Evaluates decoded or screened SMILES against domain, frozen GNN ensemble, and calibrator."""

    def __init__(
        self,
        gnn_checkpoints: list[str | Path],
        calibrator: ConformalCalibrator,
        train_smiles: list[str],
        known_smiles: set[str],
        cfg: dict[str, Any],
        device: torch.device,
        uncertainty_aware: bool = True,
        apply_domain_filter: bool = True,
        model_id: str = "gnn_ensemble",
    ) -> None:
        self.device = device
        self.cfg = cfg
        self.chem_cfg = cfg["chemistry"]
        self.search_cfg = cfg["search"]
        self.calibrator = calibrator
        self.known_smiles = set(known_smiles)
        self.uncertainty_aware = bool(uncertainty_aware)
        self.apply_domain_filter = bool(apply_domain_filter)
        self.model_id = model_id

        self.radius = int(cfg["features"]["morgan_radius"])
        self.nbits = int(cfg["features"]["morgan_nbits"])
        self.ood_threshold = float(self.chem_cfg.get("ood_similarity_threshold", 0.30))
        self.penalty_weight = float(self.search_cfg.get("uncertainty_penalty_weight", 0.5))
        self.ood_penalty = float(self.search_cfg.get("ood_penalty", 10.0))
        self.budget = int(self.search_cfg["evaluation_budget"])

        self.models_and_scalers = [load_gnn_member(p, device=device) for p in gnn_checkpoints]

        ref_fps = []
        for smi in train_smiles:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                ref_fps.append(compute_morgan_fingerprint(mol, radius=self.radius, nbits=self.nbits))
        self.train_fps = (
            np.stack(ref_fps, axis=0) if ref_fps else np.zeros((0, self.nbits), dtype=np.float32)
        )

        self.attempted_evals = 0
        self.predictor_calls = 0
        self.cache: dict[str, dict[str, Any]] = {}
        self.accepted_records: list[dict[str, Any]] = []
        self.rejection_counts: dict[str, int] = {}
        self.audit_log: list[dict[str, Any]] = []

    def _record_rejection(self, reason: str, smiles: str | None) -> None:
        self.rejection_counts[reason] = self.rejection_counts.get(reason, 0) + 1
        self.audit_log.append(
            {"attempt": self.attempted_evals, "smiles": smiles, "accepted": False, "reason": reason}
        )

    def evaluate_smiles(self, raw_smiles: str | None) -> tuple[np.ndarray, dict[str, Any] | None]:
        """Evaluate one SMILES string and return (3-objective minimization vector, record_or_None)."""
        self.attempted_evals += 1
        penalty_obj = np.array([1e4, 1e4, 1e4], dtype=np.float64)

        if raw_smiles is None:
            self._record_rejection("invalid_decode", None)
            return penalty_obj, None

        if self.apply_domain_filter:
            chk = check_molecule(raw_smiles, self.chem_cfg)
            if not chk.accepted or chk.canonical_smiles is None:
                self._record_rejection(chk.reason or "domain_rejected", raw_smiles)
                return penalty_obj, None
            can_smi = chk.canonical_smiles
            scaffold_id = chk.scaffold_id or ""
        else:
            mol = Chem.MolFromSmiles(raw_smiles)
            if mol is None:
                self._record_rejection("rdkit_parse_failed", raw_smiles)
                return penalty_obj, None
            can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
            scaffold_id = ""

        if can_smi in self.cache:
            cached = self.cache[can_smi]
            return np.array(cached["_obj"], dtype=np.float64), cached

        mol = Chem.MolFromSmiles(can_smi)
        assert mol is not None
        desc = compute_descriptors(mol)
        fp = compute_morgan_fingerprint(mol, radius=self.radius, nbits=self.nbits)
        max_sim = max_tanimoto_similarity(fp, self.train_fps)
        in_domain = bool(max_sim >= self.ood_threshold)

        graph = mol_to_graph(mol)
        self.predictor_calls += 1
        preds = [
            float(predict_gnn_model(m, sc, [graph], device=self.device, batch_size=1)[0])
            for m, sc, _ in self.models_and_scalers
        ]
        pred_mean = float(np.mean(preds))
        pred_std = float(np.std(preds, ddof=0)) if len(preds) > 1 else 0.0

        lower, upper, hw = self.calibrator.predict_interval(
            np.array([pred_mean]), np.array([pred_std])
        )
        pi_lower = float(lower[0]) if np.isfinite(lower[0]) else None
        pi_upper = float(upper[0]) if np.isfinite(upper[0]) else None
        pi_hw = float(hw[0]) if np.isfinite(hw[0]) else None

        unc_term = pi_hw if pi_hw is not None else pred_std
        if self.uncertainty_aware:
            sol_score = pred_mean - self.penalty_weight * unc_term
        else:
            sol_score = pred_mean

        ood_pen = 0.0 if (in_domain or not self.apply_domain_filter) else self.ood_penalty
        f1 = -sol_score + ood_pen
        f2 = desc["mol_weight"] / 500.0
        f3 = max_sim - 1.0  # minimizing (max_sim - 1.0) maximizes novelty

        obj = [float(f1), float(f2), float(f3)]
        record = {
            "canonical_smiles": can_smi,
            "scaffold_id": scaffold_id,
            "pred_solubility": pred_mean,
            "pred_unit": "log10(mol/L)",
            "pred_std": pred_std,
            "pi_lower": pi_lower,
            "pi_upper": pi_upper,
            "pi_half_width": pi_hw,
            "interval_available": self.calibrator.available,
            "mol_weight": desc["mol_weight"],
            "clogp": desc["clogp"],
            "tpsa": desc["tpsa"],
            "hbd": desc["hbd"],
            "hba": desc["hba"],
            "max_train_tanimoto": max_sim,
            "in_domain": in_domain,
            "novel_vs_dataset": can_smi not in self.known_smiles,
            "model_id": self.model_id,
            "verification_status": "unverified_hypothesis",
            "obj_solubility": obj[0],
            "obj_size": obj[1],
            "obj_novelty": obj[2],
            "_obj": obj,
        }
        self.cache[can_smi] = record
        self.accepted_records.append(record)
        self.audit_log.append(
            {
                "attempt": self.attempted_evals,
                "smiles": can_smi,
                "accepted": True,
                "pred_solubility": pred_mean,
                "in_domain": in_domain,
            }
        )
        return np.array(obj, dtype=np.float64), record


class _LatentDesignProblem(Problem):
    """Pymoo problem wrapping latent-space decoding and CandidateEvaluator."""

    def __init__(
        self,
        vae: SelfiesVAE,
        tokenizer: SelfiesTokenizer,
        evaluator: CandidateEvaluator,
        latent_bound: float,
        device: torch.device,
    ) -> None:
        super().__init__(
            n_var=vae.latent_dim,
            n_obj=3,
            xl=-float(latent_bound),
            xu=float(latent_bound),
        )
        self.vae = vae
        self.tokenizer = tokenizer
        self.evaluator = evaluator
        self.device = device

    def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        remaining = max(0, self.evaluator.budget - self.evaluator.attempted_evals)
        n_pop = x.shape[0]
        objs = np.full((n_pop, 3), 1e4, dtype=np.float64)
        if remaining > 0:
            to_eval = min(n_pop, remaining)
            z = torch.tensor(x[:to_eval], dtype=torch.float32, device=self.device)
            decoded = self.vae.decode_latent(z, self.tokenizer)
            for i, (_, smi) in enumerate(decoded):
                obj, _ = self.evaluator.evaluate_smiles(smi)
                objs[i] = obj
        out["F"] = objs


def run_discovery_method(
    method_name: str,
    vae: SelfiesVAE,
    tokenizer: SelfiesTokenizer,
    gnn_checkpoints: list[str | Path],
    calibrator: ConformalCalibrator,
    train_smiles: list[str],
    library_smiles: list[str],
    known_smiles: set[str],
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    apply_domain_filter: bool = True,
) -> dict[str, Any]:
    """Run one discovery method under the configured evaluation budget."""
    t0 = time.perf_counter()
    budget = int(cfg["search"]["evaluation_budget"])
    pop_size = min(int(cfg["search"]["population_size"]), budget)
    latent_bound = float(cfg["search"].get("latent_bound", 3.0))
    top_k = int(cfg["search"].get("top_k_diverse", 10))
    uncertainty_aware = method_name in ("nsga2_uncertainty", "nsga2_no_domain_filter")

    evaluator = CandidateEvaluator(
        gnn_checkpoints=gnn_checkpoints,
        calibrator=calibrator,
        train_smiles=train_smiles,
        known_smiles=known_smiles,
        cfg=cfg,
        device=device,
        uncertainty_aware=uncertainty_aware,
        apply_domain_filter=apply_domain_filter,
        model_id=f"esol_gnn_ensemble_seed{seed}",
    )

    rng = np.random.default_rng(seed)
    if method_name == "random_latent":
        z_np = rng.normal(0.0, 1.0, size=(budget, vae.latent_dim)).clip(-latent_bound, latent_bound)
        batch_sz = 64
        for start in range(0, budget, batch_sz):
            z = torch.tensor(z_np[start : start + batch_sz], dtype=torch.float32, device=device)
            for _, smi in vae.decode_latent(z, tokenizer):
                evaluator.evaluate_smiles(smi)
    elif method_name == "library_screen":
        idx = rng.permutation(len(library_smiles))[:budget]
        for i in idx:
            evaluator.evaluate_smiles(library_smiles[int(i)])
    elif method_name in ("nsga2_blind", "nsga2_uncertainty", "nsga2_no_domain_filter"):
        problem = _LatentDesignProblem(vae, tokenizer, evaluator, latent_bound=latent_bound, device=device)
        algorithm = NSGA2(pop_size=max(4, pop_size))
        n_gen = max(1, (budget + max(4, pop_size) - 1) // max(4, pop_size))
        minimize(
            problem,
            algorithm,
            termination=("n_gen", n_gen),
            seed=seed,
            verbose=False,
        )
    else:
        raise ValueError(f"Unknown discovery method: {method_name!r}")

    wall_s = time.perf_counter() - t0
    accepted = evaluator.accepted_records

    if accepted:
        objs = np.array([r["_obj"] for r in accepted], dtype=np.float64)
        nd_idx = set(pareto_non_dominated_indices(objs))
        pareto_smiles = [accepted[i]["canonical_smiles"] for i in sorted(nd_idx)]
        div_rel = set(select_diverse_subset(pareto_smiles, k=top_k))
        pareto_list = sorted(nd_idx)
        diverse_idx = {pareto_list[r] for r in div_rel}

        clean_rows = []
        for i, rec in enumerate(accepted):
            row = {k: v for k, v in rec.items() if k != "_obj"}
            row["is_pareto"] = i in nd_idx
            row["is_diverse_representative"] = i in diverse_idx
            row["method"] = method_name
            row["seed"] = seed
            clean_rows.append(row)
        cand_df = pd.DataFrame(clean_rows)
    else:
        cand_df = pd.DataFrame(
            columns=[
                "canonical_smiles",
                "scaffold_id",
                "pred_solubility",
                "pred_unit",
                "pred_std",
                "pi_lower",
                "pi_upper",
                "pi_half_width",
                "interval_available",
                "mol_weight",
                "clogp",
                "tpsa",
                "hbd",
                "hba",
                "max_train_tanimoto",
                "in_domain",
                "novel_vs_dataset",
                "model_id",
                "verification_status",
                "obj_solubility",
                "obj_size",
                "obj_novelty",
                "is_pareto",
                "is_diverse_representative",
                "method",
                "seed",
            ]
        )

    summary = {
        "method": method_name,
        "seed": seed,
        "evaluation_budget": budget,
        "attempted_evals": evaluator.attempted_evals,
        "unique_accepted": len(accepted),
        "predictor_calls": evaluator.predictor_calls,
        "pareto_count": int(cand_df["is_pareto"].sum()) if not cand_df.empty else 0,
        "in_domain_pareto_count": int(
            ((cand_df["is_pareto"]) & (cand_df["in_domain"])).sum()
        )
        if not cand_df.empty
        else 0,
        "rejection_counts": evaluator.rejection_counts,
        "wall_time_sec": round(wall_s, 3),
    }
    return {
        "candidates_df": cand_df,
        "summary": summary,
        "audit_log": evaluator.audit_log,
    }
