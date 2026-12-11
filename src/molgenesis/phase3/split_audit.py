"""Phase 3-B: Multi-boundary split integrity and dataset overlap auditing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from molgenesis.phase3.chemistry_identity import ChemistryIdentityPolicy


def verify_split_boundaries(
    splits_dir: str | Path,
    tasks: list[str],
    generator_csv: str | Path | None = None,
    candidates_df: pd.DataFrame | None = None,
    policy: ChemistryIdentityPolicy | None = None,
) -> dict[str, Any]:
    """Check pairwise canonical SMILES, normalized identity, and scaffold overlaps across boundaries."""
    pol = policy or ChemistryIdentityPolicy()
    sdir = Path(splits_dir)
    report: dict[str, Any] = {"tasks": {}, "any_forbidden_overlap": False, "identity_policy_hash": pol.policy_hash()}

    heldout_iso: set[str] = set()
    train_iso: set[str] = set()
    val_sel_iso: set[str] = set()
    heldout_scaf: set[str] = set()

    for task in tasks:
        p = sdir / f"{task}.csv"
        if not p.exists():
            report["tasks"][task] = {"status": "MISSING_INPUT", "path": str(p)}
            continue
        df = pd.read_csv(p)
        parts = {
            "train": df[df["split"] == "train"],
            "val_select": df[(df["split"] == "val") & (df["val_role"] == "val_select")],
            "val_cal": df[(df["split"] == "val") & (df["val_role"] == "val_cal")],
            "test": df[df["split"] == "test"],
        }
        if parts["val_select"].empty and parts["val_cal"].empty:
            parts["val_cal"] = df[df["split"] == "val"]

        iso_sets: dict[str, set[str]] = {}
        scaf_sets: dict[str, set[str]] = {}
        for pname, sub in parts.items():
            norm_recs = [pol.normalize(s) for s in sub["canonical_smiles"].astype(str)]
            iso_sets[pname] = {r.canonical_isomeric_smiles for r in norm_recs if r.valid and r.canonical_isomeric_smiles}
            scaf_sets[pname] = set(sub["scaffold_id"].astype(str))

        names = list(parts.keys())
        overlaps: dict[str, dict[str, int]] = {}
        leaked = False
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                id_ov = len(iso_sets[a] & iso_sets[b])
                sc_ov = len(scaf_sets[a] & scaf_sets[b])
                overlaps[f"{a}__{b}"] = {"identity_overlap": id_ov, "scaffold_overlap": sc_ov}
                if id_ov > 0 or sc_ov > 0:
                    leaked = True
                    report["any_forbidden_overlap"] = True

        train_iso.update(iso_sets["train"])
        val_sel_iso.update(iso_sets["val_select"])
        heldout_iso.update(iso_sets["val_select"] | iso_sets["val_cal"] | iso_sets["test"])
        heldout_scaf.update(scaf_sets["val_select"] | scaf_sets["val_cal"] | scaf_sets["test"])

        report["tasks"][task] = {
            "status": "AUDITED",
            "counts": {k: int(len(v)) for k, v in parts.items()},
            "pairwise_overlaps": overlaps,
            "leakage_detected": leaked,
        }

    if generator_csv is not None and Path(generator_csv).exists():
        gdf = pd.read_csv(generator_csv)
        g_iso = {
            r.canonical_isomeric_smiles
            for s in gdf["canonical_smiles"].astype(str)
            if (r := pol.normalize(s)).valid and r.canonical_isomeric_smiles
        }
        g_scaf = set(gdf["scaffold_id"].astype(str)) if "scaffold_id" in gdf.columns else set()
        ov_held_id = len(g_iso & heldout_iso)
        ov_held_sc = len(g_scaf & heldout_scaf)
        if ov_held_id > 0:
            report["any_forbidden_overlap"] = True
        report["generator"] = {
            "count": int(len(gdf)),
            "heldout_identity_overlap": ov_held_id,
            "heldout_scaffold_overlap": ov_held_sc,
        }

    if candidates_df is not None and not candidates_df.empty:
        c_iso = {
            r.canonical_isomeric_smiles
            for s in candidates_df["canonical_smiles"].astype(str)
            if (r := pol.normalize(s)).valid and r.canonical_isomeric_smiles
        }
        report["candidates_overlap"] = {
            "total_unique_candidates": len(c_iso),
            "overlap_with_train": len(c_iso & train_iso),
            "overlap_with_val_select": len(c_iso & val_sel_iso),
            "overlap_with_heldout": len(c_iso & heldout_iso),
        }

    return report
