"""Phase 3-F: Resumable, fair multi-protocol optimizer benchmark and paired-seed statistics."""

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
from molgenesis.phase2.domain import ApplicabilityDomainPolicy
from molgenesis.phase2.generator_metrics import decode_vae_with_temperature
from molgenesis.phase2.objective_contract import ObjectiveContract
from molgenesis.phase3.checkpointing import load_search_checkpoint, save_search_checkpoint
from molgenesis.phase3.dominance import compute_hv_checked, reference_pareto_indices
from molgenesis.phase3.objectives import ObjectivesV3
from molgenesis.phase3.risk_policy import RiskPolicyV3
from molgenesis.tokenizer import SelfiesTokenizer
from molgenesis.uncertainty import ConformalCalibrator
from molgenesis.vae import SelfiesVAE


class _Phase3LatentProblem(Problem):
    def __init__(
        self,
        vae: SelfiesVAE,
        tokenizer: SelfiesTokenizer,
        evaluator: Phase2CandidateEvaluator,
        latent_bound: float,
        device: torch.device,
    ) -> None:
        super().__init__(n_var=vae.latent_dim, n_obj=3, xl=-float(latent_bound), xu=float(latent_bound))
        self.vae = vae
        self.tokenizer = tokenizer
        self.evaluator = evaluator
        self.device = device

    def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        objs = np.full((x.shape[0], 3), 1e3, dtype=np.float64)
        if not self.evaluator.budget_exhausted():
            z = torch.tensor(x, dtype=torch.float32, device=self.device)
            decoded = decode_vae_with_temperature(self.vae, z, self.tokenizer, temperature=1.0)
            for i, (_, smi) in enumerate(decoded):
                if self.evaluator.budget_exhausted():
                    break
                vec, _ = self.evaluator.evaluate_smiles(smi)
                objs[i] = vec
        out["F"] = objs


def run_phase3_method(
    method: str,
    protocol: str,
    budget_limit: int,
    vae: SelfiesVAE,
    tokenizer: SelfiesTokenizer,
    task: str,
    predictor_summary: dict[str, Any],
    phase2_dir: Path,
    calibrator: ConformalCalibrator,
    domain_policy: ApplicabilityDomainPolicy,
    obj_v3: ObjectivesV3,
    risk_policy: RiskPolicyV3,
    library_smiles: list[str],
    known_sources: dict[str, str],
    base_cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    ckpt_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run one Phase 3 search method with checkpoint/resume and supported-only HV accounting."""
    contract = ObjectiveContract(
        contract_version=obj_v3.version,
        preferred_mw_target=obj_v3.preferred_mw_target,
        preferred_mw_range=obj_v3.preferred_mw_range,
        uncertainty_penalty_weight=obj_v3.penalty_lambda,
        reference_point=tuple(float(x) for x in obj_v3.reference_point),
    )
    use_unc = method in ("nsga2_uncertainty_phase2", "nsga2_uncertainty_v3")
    lam = obj_v3.phase2_lambda if method == "nsga2_uncertainty_phase2" else (obj_v3.penalty_lambda if method == "nsga2_uncertainty_v3" else 0.0)

    contract_hashes = {
        "objective_hash": obj_v3.objective_hash(),
        "risk_policy_hash": risk_policy.policy_hash(),
        "method": method,
        "protocol": protocol,
        "seed": str(seed),
    }

    ckpt_file = ckpt_dir / f"{protocol}__{method}__seed{seed}.pt" if ckpt_dir else None
    if resume and ckpt_file and ckpt_file.exists():
        saved = load_search_checkpoint(ckpt_file, contract_hashes)
        return saved

    t0 = time.perf_counter()
    evaluator = Phase2CandidateEvaluator(
        task=task,
        predictor_summary=predictor_summary,
        phase2_dir=phase2_dir,
        calibrator=calibrator,
        domain_policy=domain_policy,
        contract=contract,
        known_smiles_sources=known_sources,
        cfg=base_cfg,
        device=device,
        use_uncertainty_penalty=use_unc,
        apply_domain_constraint=True,
        penalty_weight_override=lam,
        protocol=protocol,
        budget_limit=budget_limit,
    )

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    latent_bound = float(base_cfg["search"].get("latent_bound", 3.0))
    pop_size = min(int(base_cfg["phase2"]["search"].get("population_size", 24)), max(4, budget_limit))
    max_attempts = max(budget_limit * 6, budget_limit + 40)

    if method == "library_screen":
        for idx in rng.permutation(len(library_smiles)):
            if evaluator.budget_exhausted() or evaluator.attempted_proposals >= max_attempts:
                break
            evaluator.evaluate_smiles(library_smiles[int(idx)])
    elif method == "random_latent":
        while not evaluator.budget_exhausted() and evaluator.attempted_proposals < max_attempts:
            batch = min(32, max(8, budget_limit))
            z_np = rng.normal(0.0, 1.0, size=(batch, vae.latent_dim)).clip(-latent_bound, latent_bound)
            z = torch.tensor(z_np, dtype=torch.float32, device=device)
            for _, smi in decode_vae_with_temperature(vae, z, tokenizer, temperature=1.0):
                if evaluator.budget_exhausted() or evaluator.attempted_proposals >= max_attempts:
                    break
                evaluator.evaluate_smiles(smi)
    elif method in ("nsga2_blind", "nsga2_uncertainty_phase2", "nsga2_uncertainty_v3", "risk_filter_posthoc"):
        prob = _Phase3LatentProblem(vae, tokenizer, evaluator, latent_bound, device)
        algo = NSGA2(pop_size=max(4, pop_size))
        n_gen = max(1, (max_attempts + max(4, pop_size) - 1) // max(4, pop_size))
        minimize(prob, algo, termination=("n_gen", n_gen), seed=seed, verbose=False)
    else:
        raise ValueError(f"Unknown Phase 3 method: {method!r}")

    wall_s = time.perf_counter() - t0
    recs = evaluator.records
    if recs:
        objs = np.array([[r["obj_solubility"], r["obj_size"], r["obj_novelty"]] for r in recs], dtype=np.float64)
        feas_all = np.array([r["pareto_feasible"] for r in recs], dtype=bool)
        if method == "risk_filter_posthoc":
            supp_mask = np.array(
                [
                    r["pareto_feasible"]
                    and risk_policy.evaluate_candidate(r["domain_status"], r["pi_half_width"], "risk_budget")[0]
                    for r in recs
                ],
                dtype=bool,
            )
        else:
            supp_mask = np.array(
                [r["pareto_feasible"] and (r["domain_status"] in risk_policy.permitted_domains) for r in recs],
                dtype=bool,
            )
        nd_supp = set(reference_pareto_indices(objs, feasible_mask=supp_mask))
        supp_hv = compute_hv_checked(objs, supp_mask, obj_v3.reference_point)
        feas_hv = compute_hv_checked(objs, feas_all, obj_v3.reference_point)

        clean_rows = []
        for i, r in enumerate(recs):
            row = {k: v for k, v in r.items() if k != "_opt_vec"}
            row["generation_method"] = method
            row["protocol"] = protocol
            row["selection_seed"] = seed
            row["is_supported"] = r["domain_status"] in risk_policy.permitted_domains
            row["is_pareto_supported"] = i in nd_supp
            clean_rows.append(row)
        cand_df = pd.DataFrame(clean_rows)
        scaffolds_supp = {recs[i]["scaffold_id"] for i in range(len(recs)) if supp_mask[i]}
    else:
        cand_df = pd.DataFrame()
        nd_supp = set()
        supp_hv, feas_hv = 0.0, 0.0
        scaffolds_supp = set()

    summary = {
        "method": method,
        "protocol": protocol,
        "budget_limit": budget_limit,
        "seed": seed,
        "attempted_proposals": evaluator.attempted_proposals,
        "cache_hits": evaluator.cache_hits,
        "unique_predictor_calls": evaluator.unique_predictor_calls,
        "feasible_count": evaluator.feasible_count,
        "supported_unique_yield": int(cand_df["is_supported"].sum()) if not cand_df.empty else 0,
        "supported_pareto_count": len(nd_supp),
        "supported_only_hypervolume": supp_hv,
        "feasible_hypervolume": feas_hv,
        "distinct_supported_scaffolds": len(scaffolds_supp),
        "wall_time_seconds": round(wall_s, 3),
        "budget_shortfall": (
            evaluator.unique_predictor_calls < budget_limit if protocol == "B_equal_unique" else False
        ),
    }
    result = {"summary": summary, "candidates_df": cand_df}
    if ckpt_file is not None:
        save_search_checkpoint(ckpt_file, result, contract_hashes)
    return result


def compute_paired_seed_stats(
    df: pd.DataFrame,
    primary_metric: str = "supported_only_hypervolume",
    baseline_method: str = "nsga2_blind",
    n_bootstrap: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute per-protocol paired-seed differences and bootstrap CIs across methods."""
    if df.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for proto, pgrp in df.groupby("protocol"):
        base = pgrp[pgrp["method"] == baseline_method].set_index("seed")[primary_metric]
        for method, mgrp in pgrp.groupby("method"):
            vals = mgrp[primary_metric].to_numpy(dtype=np.float64)
            ci_lo, ci_hi = None, None
            paired_diff_mean = None
            paired_ci_lo, paired_ci_hi = None, None
            if len(vals) >= 2:
                boots = [float(np.mean(rng.choice(vals, size=len(vals), replace=True))) for _ in range(n_bootstrap)]
                ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            merged = mgrp.set_index("seed")[primary_metric].align(base, join="inner")
            if len(merged[0]) >= 2 and method != baseline_method:
                diffs = (merged[0] - merged[1]).to_numpy(dtype=np.float64)
                paired_diff_mean = float(np.mean(diffs))
                pboots = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(n_bootstrap)]
                paired_ci_lo, paired_ci_hi = float(np.percentile(pboots, 2.5)), float(np.percentile(pboots, 97.5))

            rows.append(
                {
                    "protocol": proto,
                    "method": method,
                    "n_seeds": int(len(vals)),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "median": float(np.median(vals)),
                    "ci95_lo": ci_lo,
                    "ci95_hi": ci_hi,
                    "paired_diff_vs_blind_mean": paired_diff_mean,
                    "paired_diff_ci95_lo": paired_ci_lo,
                    "paired_diff_ci95_hi": paired_ci_hi,
                    "small_n_warning": len(vals) < 5,
                }
            )
    return pd.DataFrame(rows)
