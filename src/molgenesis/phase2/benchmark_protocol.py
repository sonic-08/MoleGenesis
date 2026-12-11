"""Phase 7: Fair multi-protocol search benchmark using frozen Phase 2 models."""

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

from molgenesis.phase2.candidate_constraints import Phase2CandidateEvaluator
from molgenesis.phase2.diverse_selection import select_diverse_feasible
from molgenesis.phase2.domain import ApplicabilityDomainPolicy
from molgenesis.phase2.generator_metrics import decode_vae_with_temperature
from molgenesis.phase2.objective_contract import ObjectiveContract
from molgenesis.phase2.pareto import compute_feasible_hypervolume, pareto_front_indices
from molgenesis.tokenizer import SelfiesTokenizer
from molgenesis.uncertainty import ConformalCalibrator
from molgenesis.vae import SelfiesVAE


class _Phase2LatentProblem(Problem):
    def __init__(
        self,
        vae: SelfiesVAE,
        tokenizer: SelfiesTokenizer,
        evaluator: Phase2CandidateEvaluator,
        latent_bound: float,
        temperature: float,
        device: torch.device,
    ) -> None:
        super().__init__(n_var=vae.latent_dim, n_obj=3, xl=-float(latent_bound), xu=float(latent_bound))
        self.vae = vae
        self.tokenizer = tokenizer
        self.evaluator = evaluator
        self.temperature = float(temperature)
        self.device = device

    def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        n_pop = x.shape[0]
        objs = np.full((n_pop, 3), 1e3, dtype=np.float64)
        if not self.evaluator.budget_exhausted():
            z = torch.tensor(x, dtype=torch.float32, device=self.device)
            decoded = decode_vae_with_temperature(self.vae, z, self.tokenizer, temperature=self.temperature)
            for i, (_, smi) in enumerate(decoded):
                if self.evaluator.budget_exhausted():
                    break
                obj, _ = self.evaluator.evaluate_smiles(smi)
                objs[i] = obj
        out["F"] = objs


def run_single_phase2_search(
    method_name: str,
    protocol: str,
    budget_limit: int,
    vae: SelfiesVAE,
    tokenizer: SelfiesTokenizer,
    task: str,
    predictor_summary: dict[str, Any],
    phase2_dir: Path,
    calibrator: ConformalCalibrator,
    domain_policy: ApplicabilityDomainPolicy,
    contract: ObjectiveContract,
    library_smiles: list[str],
    known_smiles_sources: dict[str, str],
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    apply_domain_constraint: bool = True,
    penalty_weight_override: float | None = None,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Run one search method under a specified fairness protocol."""
    t0 = time.perf_counter()
    s_cfg = cfg["phase2"]["search"]
    pop_size = min(int(s_cfg.get("population_size", 32)), max(4, budget_limit))
    latent_bound = float(cfg["search"].get("latent_bound", 3.0))
    top_k = int(s_cfg.get("top_k_diverse", 10))
    unc_aware = method_name in ("nsga2_uncertainty", "nsga2_no_domain_filter")

    evaluator = Phase2CandidateEvaluator(
        task=task,
        predictor_summary=predictor_summary,
        phase2_dir=phase2_dir,
        calibrator=calibrator,
        domain_policy=domain_policy,
        contract=contract,
        known_smiles_sources=known_smiles_sources,
        cfg=cfg,
        device=device,
        use_uncertainty_penalty=unc_aware,
        apply_domain_constraint=apply_domain_constraint,
        penalty_weight_override=penalty_weight_override,
        protocol=protocol,
        budget_limit=budget_limit,
    )

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    max_attempts_guard = max(budget_limit * 6, budget_limit + 50)

    if method_name == "library_screen":
        perm = rng.permutation(len(library_smiles))
        for idx in perm:
            if evaluator.budget_exhausted() or evaluator.attempted_proposals >= max_attempts_guard:
                break
            evaluator.evaluate_smiles(library_smiles[int(idx)])
    elif method_name == "random_latent":
        while not evaluator.budget_exhausted() and evaluator.attempted_proposals < max_attempts_guard:
            batch = min(64, max(8, budget_limit))
            z_np = rng.normal(0.0, 1.0, size=(batch, vae.latent_dim)).clip(-latent_bound, latent_bound)
            z = torch.tensor(z_np, dtype=torch.float32, device=device)
            for _, smi in decode_vae_with_temperature(vae, z, tokenizer, temperature=temperature):
                if evaluator.budget_exhausted() or evaluator.attempted_proposals >= max_attempts_guard:
                    break
                evaluator.evaluate_smiles(smi)
    elif method_name in ("nsga2_blind", "nsga2_uncertainty", "nsga2_no_domain_filter"):
        problem = _Phase2LatentProblem(vae, tokenizer, evaluator, latent_bound, temperature, device)
        algo = NSGA2(pop_size=max(4, pop_size))
        n_gen = max(1, (max_attempts_guard + max(4, pop_size) - 1) // max(4, pop_size))
        minimize(problem, algo, termination=("n_gen", n_gen), seed=seed, verbose=False)
    else:
        raise ValueError(f"Unknown Phase 2 search method: {method_name!r}")

    wall_sec = time.perf_counter() - t0
    recs = evaluator.records
    if recs:
        objs = np.array([[r["obj_solubility"], r["obj_size"], r["obj_novelty"]] for r in recs], dtype=np.float64)
        feas_mask = np.array([r["pareto_feasible"] for r in recs], dtype=bool)
        nd_set = set(pareto_front_indices(objs, feasible_mask=feas_mask))
        feas_hv = compute_feasible_hypervolume(objs, feas_mask, contract.reference_point)
        nd_sorted = sorted(nd_set)
        div_rel = set(
            select_diverse_feasible(
                [recs[i]["canonical_smiles"] for i in nd_sorted],
                [True] * len(nd_sorted),
                k=top_k,
                radius=int(cfg["features"]["morgan_radius"]),
                nbits=int(cfg["features"]["morgan_nbits"]),
            )
        )
        diverse_set = {nd_sorted[i] for i in div_rel}

        rows = []
        for i, rec in enumerate(recs):
            row = {k: v for k, v in rec.items() if k != "_opt_vec"}
            row["generation_method"] = method_name
            row["protocol"] = protocol
            row["seed"] = seed
            row["is_pareto"] = i in nd_set
            row["is_diverse_representative"] = i in diverse_set
            rows.append(row)
        cand_df = pd.DataFrame(rows)
        feas_df = cand_df[cand_df["pareto_feasible"]]
    else:
        cand_df = pd.DataFrame()
        feas_df = pd.DataFrame()
        nd_set = set()
        feas_hv = 0.0

    summary = {
        "method": method_name,
        "protocol": protocol,
        "budget_limit": budget_limit,
        "seed": seed,
        "attempted_proposals": evaluator.attempted_proposals,
        "cache_hits": evaluator.cache_hits,
        "unique_predictor_calls": evaluator.unique_predictor_calls,
        "feasible_count": evaluator.feasible_count,
        "feasible_rate_per_proposal": evaluator.feasible_count / max(1, evaluator.attempted_proposals),
        "pareto_feasible_count": len(nd_set),
        "feasible_hypervolume": feas_hv,
        "mean_feasible_pred_logS": float(feas_df["pred_logS"].mean()) if not feas_df.empty else None,
        "mean_feasible_mw": float(feas_df["mol_weight"].mean()) if not feas_df.empty else None,
        "supported_fraction_of_unique": float((cand_df["domain_status"] == "supported").mean()) if not cand_df.empty else 0.0,
        "wall_time_sec": round(wall_sec, 3),
        "budget_shortfall": (
            evaluator.unique_predictor_calls < budget_limit
            if protocol == "B_equal_unique"
            else evaluator.feasible_count < budget_limit if protocol == "C_equal_feasible" else False
        ),
        "rejection_counts": evaluator.rejection_counts,
        "hv_trajectory": evaluator.hv_trajectory,
    }
    return {"candidates_df": cand_df, "summary": summary}
