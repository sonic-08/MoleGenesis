"""Dataset downloading, schema verification, standardization, and preparation."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from molgenesis.artifacts import atomic_write_json, atomic_write_text, sha256_file
from molgenesis.chemistry import check_molecule
from molgenesis.splits import audit_splits, scaffold_split


def download_datasets(
    cfg: dict[str, Any],
    workdir: str | Path,
    overwrite: bool = False,
    timeout: int = 60,
) -> dict[str, Any]:
    """Download configured datasets to WORKDIR/data/raw/ with checksums and provenance."""
    raw_dir = Path(workdir) / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sources = cfg["data"]["sources"]
    manifest: dict[str, Any] = {
        "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "datasets": {},
    }

    for name, meta in sources.items():
        url = meta["url"]
        ext = ".csv"
        dest = raw_dir / f"{name}{ext}"

        if dest.exists() and not overwrite:
            row_count = _count_csv_rows(dest)
            manifest["datasets"][name] = {
                "path": str(dest),
                "url": url,
                "license": meta.get("license", "unknown"),
                "sha256": sha256_file(dest),
                "size_bytes": dest.stat().st_size,
                "row_count": row_count,
                "cached": True,
            }
            continue

        try:
            resp = requests.get(url, timeout=timeout, stream=True)
            resp.raise_for_status()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download dataset '{name}' from {url}. "
                f"If offline or blocked, manually place the CSV at {dest}. Error: {exc}"
            ) from exc

        tmp = dest.with_suffix(".csv.tmp")
        try:
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
            tmp.replace(dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

        # Verify readable CSV and required columns
        header_df = pd.read_csv(dest, nrows=5)
        smiles_col = meta["smiles_col"]
        if smiles_col not in header_df.columns:
            raise ValueError(
                f"Dataset '{name}' missing expected SMILES column {smiles_col!r}. "
                f"Found columns: {list(header_df.columns)}"
            )
        if "target_col" in meta and meta["target_col"] not in header_df.columns:
            raise ValueError(
                f"Dataset '{name}' missing expected target column {meta['target_col']!r}. "
                f"Found columns: {list(header_df.columns)}"
            )

        manifest["datasets"][name] = {
            "path": str(dest),
            "url": url,
            "license": meta.get("license", "unknown"),
            "sha256": sha256_file(dest),
            "size_bytes": dest.stat().st_size,
            "row_count": _count_csv_rows(dest),
            "cached": False,
        }

    atomic_write_json(Path(workdir) / "data" / "download_manifest.json", manifest)
    return manifest


def _count_csv_rows(path: Path) -> int:
    with open(path, "rb") as fh:
        return max(0, sum(1 for _ in fh) - 1)


def prepare_datasets(cfg: dict[str, Any], workdir: str | Path) -> dict[str, Any]:
    """Standardize, deduplicate, split labeled tasks, and prepare leakage-free generator corpus."""
    wd = Path(workdir)
    raw_dir = wd / "data" / "raw"
    proc_dir = wd / "data" / "processed"
    splits_dir = wd / "splits"
    proc_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    chem_cfg = cfg["chemistry"]
    seed = int(cfg["seed"])
    tasks: list[str] = list(data_cfg["tasks"])
    labeled_limit = data_cfg.get("labeled_limit_per_task")
    generator_limit = data_cfg.get("generator_limit")
    split_fractions = data_cfg["split_fractions"]
    cal_frac = float(data_cfg.get("calibration_fraction_of_val", 0.5))
    min_cal = int(data_cfg.get("min_calibration_samples", 20))

    rejections: list[dict[str, Any]] = []
    task_summaries: dict[str, Any] = {}
    heldout_smiles: set[str] = set()
    heldout_scaffolds: set[str] = set()

    for task in tasks:
        meta = data_cfg["sources"][task]
        raw_path = raw_dir / f"{task}.csv"
        if not raw_path.exists():
            raise FileNotFoundError(f"Raw dataset missing for task '{task}': {raw_path}")

        raw_df = pd.read_csv(raw_path)
        smiles_col = meta["smiles_col"]
        target_col = meta["target_col"]
        id_col = meta.get("id_col")
        unit = meta.get("unit", "")

        if smiles_col not in raw_df.columns or target_col not in raw_df.columns:
            raise ValueError(
                f"Task '{task}' CSV missing required columns ({smiles_col}, {target_col}). "
                f"Got {list(raw_df.columns)}"
            )

        accepted_rows: list[dict[str, Any]] = []
        for idx, row in raw_df.iterrows():
            orig_smiles = row[smiles_col]
            target_val = pd.to_numeric(row[target_col], errors="coerce")
            mol_id = str(row[id_col]) if id_col and id_col in raw_df.columns else f"{task}_{idx}"

            if pd.isna(target_val) or not np.isfinite(float(target_val)):
                rejections.append(
                    {
                        "task": task,
                        "molecule_id": mol_id,
                        "original_smiles": orig_smiles,
                        "reason": "missing_or_nonfinite_target",
                    }
                )
                continue

            chk = check_molecule(orig_smiles, chem_cfg)
            if not chk.accepted or chk.canonical_smiles is None or chk.scaffold_id is None:
                rejections.append(
                    {
                        "task": task,
                        "molecule_id": mol_id,
                        "original_smiles": orig_smiles,
                        "reason": chk.reason or "domain_rejected",
                    }
                )
                continue

            accepted_rows.append(
                {
                    "molecule_id": mol_id,
                    "original_smiles": str(orig_smiles).strip(),
                    "canonical_smiles": chk.canonical_smiles,
                    "scaffold_id": chk.scaffold_id,
                    "task": task,
                    "target": float(target_val),
                    "unit": unit,
                    "source": task,
                }
            )

        clean_df = pd.DataFrame(accepted_rows)
        if clean_df.empty:
            raise RuntimeError(f"No valid molecules remained for task '{task}' after domain filtering.")

        # Deduplicate by canonical_smiles; report conflicting measurements
        dedup_rows: list[dict[str, Any]] = []
        conflicts = 0
        for can_smi, grp in clean_df.groupby("canonical_smiles", sort=True):
            if len(grp) > 1:
                std = float(grp["target"].std(ddof=0))
                if std > 0.5:
                    conflicts += 1
                    rejections.append(
                        {
                            "task": task,
                            "molecule_id": grp.iloc[0]["molecule_id"],
                            "original_smiles": can_smi,
                            "reason": f"conflicting_duplicate_targets_std_{std:.3f}",
                        }
                    )
                    continue
            first = grp.iloc[0].to_dict()
            first["target"] = float(grp["target"].mean())
            dedup_rows.append(first)

        dedup_df = pd.DataFrame(dedup_rows).sort_values("canonical_smiles").reset_index(drop=True)

        if labeled_limit is not None and len(dedup_df) > int(labeled_limit):
            dedup_df = (
                dedup_df.sample(n=int(labeled_limit), random_state=seed)
                .sort_values("canonical_smiles")
                .reset_index(drop=True)
            )

        split_df = scaffold_split(
            dedup_df,
            split_fractions=split_fractions,
            seed=seed,
            calibration_fraction_of_val=cal_frac,
            min_calibration_samples=min_cal,
        )
        audit = audit_splits(split_df)
        if audit["leakage_detected"]:
            raise RuntimeError(f"Split leakage detected for task '{task}': {audit}")

        for split_name in ("val", "test"):
            sub = split_df[split_df["split"] == split_name]
            heldout_smiles.update(sub["canonical_smiles"].astype(str).tolist())
            heldout_scaffolds.update(sub["scaffold_id"].astype(str).tolist())

        proc_path = proc_dir / f"{task}.csv"
        split_path = splits_dir / f"{task}.csv"
        atomic_write_text(proc_path, split_df.to_csv(index=False))
        atomic_write_text(split_path, split_df.to_csv(index=False))

        task_summaries[task] = {
            "raw_rows": int(len(raw_df)),
            "accepted_rows": int(len(clean_df)),
            "dedup_rows": int(len(dedup_df)),
            "conflicting_duplicates_removed": int(conflicts),
            "split_audit": audit,
            "processed_path": str(proc_path),
            "split_path": str(split_path),
        }

    # Prepare generator corpus (MOSES) with leakage prevention
    moses_meta = data_cfg["sources"]["moses"]
    moses_raw_path = raw_dir / "moses.csv"
    if not moses_raw_path.exists():
        raise FileNotFoundError(f"Raw MOSES dataset missing: {moses_raw_path}")

    exclude_scaffolds = bool(data_cfg.get("exclude_heldout_scaffolds_from_vae", True))
    gen_rows: list[dict[str, Any]] = []
    seen_gen_smiles: set[str] = set()
    excluded_smiles_overlap = 0
    excluded_scaffold_overlap = 0

    # Read bounded chunks to avoid excessive memory usage on large MOSES files
    read_limit = int(generator_limit) * 3 if generator_limit is not None else None
    moses_iter = pd.read_csv(moses_raw_path, chunksize=5000, nrows=read_limit)
    smiles_col = moses_meta["smiles_col"]

    for chunk in moses_iter:
        if smiles_col not in chunk.columns:
            raise ValueError(f"MOSES CSV missing column {smiles_col!r}. Got {list(chunk.columns)}")
        for idx, raw_smi in enumerate(chunk[smiles_col].tolist()):
            chk = check_molecule(raw_smi, chem_cfg)
            if not chk.accepted or chk.canonical_smiles is None or chk.scaffold_id is None:
                rejections.append(
                    {
                        "task": "moses",
                        "molecule_id": f"moses_{idx}",
                        "original_smiles": raw_smi,
                        "reason": chk.reason or "domain_rejected",
                    }
                )
                continue
            if chk.canonical_smiles in seen_gen_smiles:
                continue
            if chk.canonical_smiles in heldout_smiles:
                excluded_smiles_overlap += 1
                continue
            if exclude_scaffolds and chk.scaffold_id in heldout_scaffolds:
                excluded_scaffold_overlap += 1
                continue

            seen_gen_smiles.add(chk.canonical_smiles)
            gen_rows.append(
                {
                    "molecule_id": f"moses_{len(gen_rows)}",
                    "original_smiles": str(raw_smi).strip(),
                    "canonical_smiles": chk.canonical_smiles,
                    "scaffold_id": chk.scaffold_id,
                    "task": "generator",
                    "target": np.nan,
                    "unit": "",
                    "split": "train",
                    "source": "moses",
                }
            )
            if generator_limit is not None and len(gen_rows) >= int(generator_limit):
                break
        if generator_limit is not None and len(gen_rows) >= int(generator_limit):
            break

    gen_df = pd.DataFrame(gen_rows)
    if gen_df.empty:
        raise RuntimeError("Generator dataset is empty after domain filtering and leakage exclusion.")

    gen_path = proc_dir / "generator.csv"
    atomic_write_text(gen_path, gen_df.to_csv(index=False))

    rej_df = pd.DataFrame(rejections)
    rej_path = wd / "data" / "rejections.csv"
    atomic_write_text(rej_path, rej_df.to_csv(index=False))

    data_manifest = {
        "prepared_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "domain_version": chem_cfg.get("domain_version", "1.0.0"),
        "scaffold_strategy": "murcko_with_acyclic_canonical",
        "seed": seed,
        "tasks": task_summaries,
        "generator": {
            "count": int(len(gen_df)),
            "excluded_heldout_smiles_overlap": int(excluded_smiles_overlap),
            "excluded_heldout_scaffold_overlap": int(excluded_scaffold_overlap),
            "exclude_heldout_scaffolds_from_vae": exclude_scaffolds,
            "processed_path": str(gen_path),
        },
        "total_rejections": int(len(rej_df)),
        "rejections_path": str(rej_path),
    }
    manifest_path = wd / "data" / "data_manifest.json"
    atomic_write_json(manifest_path, data_manifest)
    return data_manifest
