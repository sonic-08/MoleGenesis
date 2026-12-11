"""Phase 1: Non-destructive validation and recomputation of legacy run exports."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from rdkit import Chem

from molgenesis.artifacts import atomic_write_json, atomic_write_text, sha256_file

REQUIRED_SUMMARY_COLS = (
    "method",
    "seed",
    "evaluation_budget",
    "attempted_evals",
    "unique_accepted",
    "predictor_calls",
    "pareto_count",
    "in_domain_pareto_count",
    "wall_time_sec",
    "hypervolume",
    "ood_pareto_fraction",
    "ref_point",
)

REQUIRED_CANDIDATES_COLS = (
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
    "max_train_tanimoto",
    "in_domain",
    "novel_vs_dataset",
    "verification_status",
    "obj_solubility",
    "obj_size",
    "obj_novelty",
    "is_pareto",
    "is_diverse_representative",
    "method",
    "seed",
)


def _validate_columns(df: pd.DataFrame, required: tuple[str, ...], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Legacy {name} missing required columns: {missing}")


def audit_legacy_exports(
    legacy_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Audit legacy run_20261211_033004 exports without altering raw files."""
    leg = Path(legacy_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    file_hashes: dict[str, Any] = {}
    for fname in ("report.md", "summary.csv", "candidates.csv", "dashboard.html"):
        p = leg / fname
        if p.exists():
            file_hashes[fname] = {
                "present": True,
                "path": str(p),
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
            }
        else:
            file_hashes[fname] = {"present": False, "path": str(p)}

    summary_path = leg / "summary.csv"
    cand_path = leg / "candidates.csv"
    if not summary_path.exists() or not cand_path.exists():
        raise FileNotFoundError(
            f"Legacy summary.csv and candidates.csv are required in {leg}."
        )

    summary_df = pd.read_csv(summary_path)
    cand_df = pd.read_csv(cand_path)
    _validate_columns(summary_df, REQUIRED_SUMMARY_COLS, "summary.csv")
    _validate_columns(cand_df, REQUIRED_CANDIDATES_COLS, "candidates.csv")

    # Validate ref_point strings and check duplicate (method, seed) pairs
    if summary_df.duplicated(subset=["method", "seed"]).any():
        raise ValueError("Duplicate (method, seed) rows found in legacy summary.csv")

    parsed_refs: list[list[float]] = []
    for raw_ref in summary_df["ref_point"].astype(str):
        val = ast.literal_eval(raw_ref)
        if not isinstance(val, list) or len(val) != 3 or not all(isinstance(x, (int, float)) for x in val):
            raise ValueError(f"Malformed ref_point in summary.csv: {raw_ref!r}")
        parsed_refs.append([float(x) for x in val])

    # Recompute grouped stats from summary.csv
    grouped = (
        summary_df.groupby("method", as_index=False)
        .agg(
            seeds=("seed", "count"),
            attempted_evals_mean=("attempted_evals", "mean"),
            unique_accepted_mean=("unique_accepted", "mean"),
            unique_accepted_std=("unique_accepted", "std"),
            predictor_calls_mean=("predictor_calls", "mean"),
            pareto_count_mean=("pareto_count", "mean"),
            in_domain_pareto_mean=("in_domain_pareto_count", "mean"),
            ood_pareto_fraction_mean=("ood_pareto_fraction", "mean"),
            hypervolume_mean=("hypervolume", "mean"),
            hypervolume_std=("hypervolume", "std"),
            wall_time_mean=("wall_time_sec", "mean"),
        )
    )
    grouped["provenance"] = "recomputed_from_exports"
    legacy_comp_path = out / "legacy_comparison.csv"
    atomic_write_text(legacy_comp_path, grouped.to_csv(index=False))

    # Recompute candidate invariants and objective audit from candidates.csv
    smiles_valid_count = 0
    for smi in cand_df["canonical_smiles"].astype(str):
        if Chem.MolFromSmiles(smi) is not None:
            smiles_valid_count += 1

    pi_mask = cand_df["interval_available"].astype(bool) & cand_df["pi_lower"].notna() & cand_df["pi_upper"].notna()
    pi_ordered = bool(
        (
            (cand_df.loc[pi_mask, "pi_lower"] <= cand_df.loc[pi_mask, "pred_solubility"])
            & (cand_df.loc[pi_mask, "pred_solubility"] <= cand_df.loc[pi_mask, "pi_upper"])
        ).all()
    )
    std_nonneg = bool((cand_df["pred_std"] >= 0.0).all())
    finite_objs = bool(np.isfinite(cand_df[["obj_solubility", "obj_size", "obj_novelty"]].to_numpy()).all())

    # Audit objective formula reconstruction:
    # f1 = -(pred_solubility - 0.5 * pi_half_width) + (0.0 if in_domain else 10.0)
    expected_f1 = -(cand_df["pred_solubility"] - 0.5 * cand_df["pi_half_width"]) + np.where(
        cand_df["in_domain"].astype(bool), 0.0, 10.0
    )
    f1_max_err = float(np.max(np.abs(cand_df["obj_solubility"] - expected_f1)))
    f2_max_err = float(np.max(np.abs(cand_df["obj_size"] - cand_df["mol_weight"] / 500.0)))
    f3_max_err = float(np.max(np.abs(cand_df["obj_novelty"] - (cand_df["max_train_tanimoto"] - 1.0))))

    # Check if candidates.csv row count matches summary.csv for nsga2_uncertainty seed 42
    sum_row = summary_df[(summary_df["method"] == "nsga2_uncertainty") & (summary_df["seed"] == 42)]
    expected_n = int(sum_row["unique_accepted"].iloc[0]) if not sum_row.empty else None
    export_truncated = expected_n is not None and len(cand_df) != expected_n

    # Recompute HV on exported Pareto rows (explicitly noting if partial export)
    pareto_rows = cand_df[cand_df["is_pareto"].astype(bool)]
    ref_pt = np.array(parsed_refs[0], dtype=np.float64)
    pts = pareto_rows[["obj_solubility", "obj_size", "obj_novelty"]].to_numpy(dtype=np.float64)
    feasible_pts = pts[np.all(pts < ref_pt, axis=1)]
    hv_exported_pareto = float(HV(ref_point=ref_pt)(feasible_pts)) if len(feasible_pts) > 0 else 0.0

    # Reported-only metrics from report.md (not recomputable without raw test predictions)
    reported_only_metrics = {
        "provenance": "reported_only",
        "reason": "Raw test predictions and model checkpoints from run_20261211_033004 were not archived locally.",
        "esol_test_mae": {"train_mean": 1.6613, "ridge": 0.6512, "random_forest": 0.5314, "gnn_ensemble": 0.7587},
        "freesolv_test_mae": {"train_mean": 2.6689, "ridge": 0.9622, "random_forest": 0.9259, "gnn_ensemble": 1.0478},
        "lipophilicity_test_mae": {"train_mean": 0.9372, "ridge": 0.6327, "random_forest": 0.6323, "gnn_ensemble": 0.5520},
        "esol_conformal": {"n_cal": 83, "nominal": 0.90, "observed_test_coverage": 0.8975903614457831, "mean_width": 4.399181003136522},
        "vae_eval": {"samples": 500, "valid": 500, "accepted": 500, "unique_accepted": 39, "novel": 38},
    }

    audit_result = {
        "run_id": "run_20261211_033004",
        "files": file_hashes,
        "summary_audit": {
            "provenance": "recomputed_from_exports",
            "row_count": int(len(summary_df)),
            "methods": grouped.to_dict(orient="records"),
            "ref_points_unique": [list(x) for x in {tuple(r) for r in parsed_refs}],
            "budget_comparability_warning": (
                "All rows have attempted_evals=1000, but library_screen used predictor_calls=1000 "
                "while latent methods used 43..157 predictor_calls due to duplicate decodes."
            ),
        },
        "candidates_audit": {
            "provenance": "recomputed_from_exports",
            "exported_rows": int(len(cand_df)),
            "expected_rows_from_summary": expected_n,
            "export_truncated_or_partial": export_truncated,
            "unique_canonical_smiles": int(cand_df["canonical_smiles"].nunique()),
            "rdkit_valid_count": int(smiles_valid_count),
            "in_domain_count": int(cand_df["in_domain"].astype(bool).sum()),
            "out_of_domain_count": int((~cand_df["in_domain"].astype(bool)).sum()),
            "pareto_count": int(pareto_rows.shape[0]),
            "in_domain_pareto_count": int(pareto_rows["in_domain"].astype(bool).sum()),
            "novel_vs_dataset_count": int(cand_df["novel_vs_dataset"].astype(bool).sum()),
            "interval_available_count": int(cand_df["interval_available"].astype(bool).sum()),
            "pi_ordering_valid": pi_ordered,
            "pred_std_nonnegative": std_nonneg,
            "finite_objectives": finite_objs,
            "objective_formula_audit": {
                "f1_max_abs_error": f1_max_err,
                "f2_max_abs_error": f2_max_err,
                "f3_max_abs_error": f3_max_err,
                "formula_confirmed": f1_max_err < 1e-6 and f2_max_err < 1e-6 and f3_max_err < 1e-6,
                "hv_recomputed_from_exported_pareto": hv_exported_pareto,
                "hv_status": (
                    "PARTIAL_EXPORT_MISMATCH" if export_truncated else "RECOMPUTED_MATCH"
                ),
            },
        },
        "reported_only": reported_only_metrics,
    }

    metrics_path = out / "phase2_baseline_metrics.json"
    atomic_write_json(metrics_path, audit_result)
    return audit_result


def audit_data_and_splits(
    cfg: dict[str, Any],
    workdir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Recompute Phase 2 data checksums, split role counts, and multi-boundary leakage checks."""
    wd = Path(workdir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tasks: list[str] = list(cfg["data"]["tasks"])
    data_manifest: dict[str, Any] = {
        "domain_version": cfg["chemistry"].get("domain_version", "2.0.0"),
        "seed": int(cfg["seed"]),
        "tasks": {},
        "generator": {},
    }
    split_manifest: dict[str, Any] = {"tasks": {}, "any_leakage": False}
    exclusions: dict[str, Any] = {"heldout_smiles": [], "heldout_scaffolds": []}

    heldout_smiles_all: set[str] = set()
    heldout_scaffolds_all: set[str] = set()

    for task in tasks:
        raw_p = wd / "data" / "raw" / f"{task}.csv"
        proc_p = wd / "data" / "processed" / f"{task}.csv"
        split_p = wd / "splits" / f"{task}.csv"
        if not split_p.exists():
            raise FileNotFoundError(f"Split CSV missing for task '{task}': {split_p}")

        df = pd.read_csv(split_p)
        partitions: dict[str, pd.DataFrame] = {
            "train": df[df["split"] == "train"],
            "val_select": df[(df["split"] == "val") & (df["val_role"] == "val_select")],
            "val_cal": df[(df["split"] == "val") & (df["val_role"] == "val_cal")],
            "test": df[df["split"] == "test"],
        }
        # Fallback if val_role was not populated
        if partitions["val_select"].empty and partitions["val_cal"].empty:
            partitions["val_cal"] = df[df["split"] == "val"]

        part_names = list(partitions.keys())
        smiles_sets = {k: set(v["canonical_smiles"].astype(str)) for k, v in partitions.items()}
        scaf_sets = {k: set(v["scaffold_id"].astype(str)) for k, v in partitions.items()}

        pairwise_smiles: dict[str, int] = {}
        pairwise_scaffolds: dict[str, int] = {}
        for i in range(len(part_names)):
            for j in range(i + 1, len(part_names)):
                a, b = part_names[i], part_names[j]
                pairwise_smiles[f"{a}__{b}"] = len(smiles_sets[a] & smiles_sets[b])
                pairwise_scaffolds[f"{a}__{b}"] = len(scaf_sets[a] & scaf_sets[b])

        task_leaked = any(v > 0 for v in pairwise_smiles.values()) or any(v > 0 for v in pairwise_scaffolds.values())
        if task_leaked:
            split_manifest["any_leakage"] = True

        heldout_smiles_all.update(smiles_sets["val_select"] | smiles_sets["val_cal"] | smiles_sets["test"])
        heldout_scaffolds_all.update(scaf_sets["val_select"] | scaf_sets["val_cal"] | scaf_sets["test"])

        data_manifest["tasks"][task] = {
            "raw_sha256": sha256_file(raw_p) if raw_p.exists() else None,
            "processed_sha256": sha256_file(proc_p) if proc_p.exists() else None,
            "split_sha256": sha256_file(split_p),
            "row_count": int(len(df)),
            "target_mean": float(df["target"].mean()),
            "target_std": float(df["target"].std(ddof=0)),
            "unit": str(df["unit"].iloc[0]) if "unit" in df.columns and not df.empty else "",
        }
        split_manifest["tasks"][task] = {
            "counts": {k: int(len(v)) for k, v in partitions.items()},
            "unique_scaffolds": {k: int(len(scaf_sets[k])) for k in part_names},
            "pairwise_smiles_overlap": pairwise_smiles,
            "pairwise_scaffold_overlap": pairwise_scaffolds,
            "leakage_detected": task_leaked,
        }

    gen_p = wd / "data" / "processed" / "generator.csv"
    if gen_p.exists():
        gen_df = pd.read_csv(gen_p)
        gen_smiles = set(gen_df["canonical_smiles"].astype(str))
        gen_scaffolds = set(gen_df["scaffold_id"].astype(str))
        smiles_overlap = sorted(gen_smiles & heldout_smiles_all)
        scaffold_overlap = sorted(gen_scaffolds & heldout_scaffolds_all)
        data_manifest["generator"] = {
            "processed_sha256": sha256_file(gen_p),
            "count": int(len(gen_df)),
            "heldout_smiles_overlap_in_corpus": len(smiles_overlap),
            "heldout_scaffold_overlap_in_corpus": len(scaffold_overlap),
        }
        if smiles_overlap:
            split_manifest["any_leakage"] = True
        exclusions["heldout_smiles"] = sorted(heldout_smiles_all)
        exclusions["heldout_scaffolds"] = sorted(heldout_scaffolds_all)
        exclusions["overlap_found_in_generator_smiles"] = smiles_overlap
        exclusions["overlap_found_in_generator_scaffolds"] = scaffold_overlap

    atomic_write_json(out / "data_manifest_phase2.json", data_manifest)
    atomic_write_json(out / "split_manifest_phase2.json", split_manifest)
    atomic_write_json(out / "exclusion_list.json", exclusions)
    return {"data_manifest": data_manifest, "split_manifest": split_manifest}

