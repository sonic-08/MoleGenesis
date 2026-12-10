"""Deterministic scaffold-grouped data splitting and leakage auditing."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd


def scaffold_split(
    df: pd.DataFrame,
    split_fractions: list[float] | tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    calibration_fraction_of_val: float = 0.50,
    min_calibration_samples: int = 20,
) -> pd.DataFrame:
    """Assign deterministic scaffold-grouped train/val/test splits and val_role.

    Large scaffold groups are sorted deterministically (with seeded tie-breaking) and
    assigned to keep train/val/test proportions close to split_fractions while ensuring
    zero scaffold_id and zero canonical_smiles overlap across splits.
    """
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if "scaffold_id" not in df.columns or "canonical_smiles" not in df.columns:
        raise ValueError("DataFrame must contain 'scaffold_id' and 'canonical_smiles'.")

    frac_train, frac_val, frac_test = [float(x) for x in split_fractions]
    total = len(df)
    target_train = total * frac_train
    target_val = total * frac_val
    target_test = total * frac_test

    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, scaf in enumerate(df["scaffold_id"].astype(str).tolist()):
        groups[scaf].append(idx)

    # Sort groups by descending size, breaking ties with a deterministic random key
    group_items = list(groups.items())
    tie_breakers = rng.random(len(group_items))
    ordered_groups = [
        item
        for item, _ in sorted(
            zip(group_items, tie_breakers),
            key=lambda pair: (-len(pair[0][1]), pair[1]),
        )
    ]

    counts = {"train": 0, "val": 0, "test": 0}
    targets = {"train": target_train, "val": target_val, "test": target_test}
    assigned = [""] * total

    for _, indices in ordered_groups:
        # Ensure non-empty val and test when dataset has >= 3 groups
        empty_splits = [s for s in ("train", "val", "test") if counts[s] == 0]
        if empty_splits and len(ordered_groups) >= 3:
            # Prefer filling train first if empty, else val, else test
            chosen = empty_splits[0]
        else:
            # Pick split with largest remaining deficit relative to target
            deficits = {s: targets[s] - counts[s] for s in ("train", "val", "test")}
            chosen = max(deficits, key=lambda s: deficits[s])

        for idx in indices:
            assigned[idx] = chosen
        counts[chosen] += len(indices)

    out = df.copy()
    out["split"] = assigned

    # Partition validation split into model-selection (val_select) and calibration (val_cal)
    # while keeping scaffold groups intact.
    val_indices = out.index[out["split"] == "val"].tolist()
    val_roles = ["none"] * len(out)
    if len(val_indices) >= min_calibration_samples * 2:
        val_scaffolds: dict[str, list[int]] = defaultdict(list)
        for pos in range(len(out)):
            if out.iloc[pos]["split"] == "val":
                val_scaffolds[str(out.iloc[pos]["scaffold_id"])].append(pos)
        scaf_keys = list(val_scaffolds.keys())
        rng.shuffle(scaf_keys)
        cal_target = max(min_calibration_samples, int(round(len(val_indices) * calibration_fraction_of_val)))
        cal_count = 0
        for sk in scaf_keys:
            role = "val_cal" if cal_count < cal_target else "val_select"
            for pos in val_scaffolds[sk]:
                val_roles[pos] = role
            if role == "val_cal":
                cal_count += len(val_scaffolds[sk])
    else:
        # When validation set is small (e.g. smoke mode), reserve all of val for calibration
        # and rely on training-only CV for baseline tuning.
        for pos in range(len(out)):
            if out.iloc[pos]["split"] == "val":
                val_roles[pos] = "val_cal"

    out["val_role"] = val_roles
    return out


def audit_splits(df: pd.DataFrame) -> dict[str, Any]:
    """Audit split sizes, scaffold overlap, and canonical SMILES overlap."""
    splits = {}
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        splits[split_name] = {
            "count": int(len(sub)),
            "unique_smiles": set(sub["canonical_smiles"].astype(str)),
            "unique_scaffolds": set(sub["scaffold_id"].astype(str)),
        }

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    smiles_overlaps: dict[str, int] = {}
    scaffold_overlaps: dict[str, int] = {}
    for a, b in pairs:
        smiles_overlaps[f"{a}__{b}"] = len(splits[a]["unique_smiles"] & splits[b]["unique_smiles"])
        scaffold_overlaps[f"{a}__{b}"] = len(splits[a]["unique_scaffolds"] & splits[b]["unique_scaffolds"])

    leaked = any(v > 0 for v in smiles_overlaps.values()) or any(v > 0 for v in scaffold_overlaps.values())
    return {
        "counts": {k: v["count"] for k, v in splits.items()},
        "unique_scaffolds": {k: len(v["unique_scaffolds"]) for k, v in splits.items()},
        "smiles_overlaps": smiles_overlaps,
        "scaffold_overlaps": scaffold_overlaps,
        "leakage_detected": leaked,
    }
