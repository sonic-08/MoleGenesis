"""Phase 3-A: Freeze immutable Phase 2 snapshot and reconcile summary metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from molgenesis.artifacts import atomic_write_json, atomic_write_text
from molgenesis.phase3.provenance import copy_immutable_with_hash
from molgenesis.runtime import configure_logging


def freeze_and_reconcile_phase2(
    input_dir: Path | None,
    output_dir: Path,
    explicit_files: dict[str, Path | None] | None = None,
) -> dict[str, Any]:
    """Copy Phase 2 exports into an immutable snapshot, verify hashes, and reconcile counts."""
    snap_dir = output_dir / "phase2_snapshot"
    audits_dir = output_dir.parent / "audits"
    manifests_dir = output_dir.parent / "manifests"
    snap_dir.mkdir(parents=True, exist_ok=True)
    audits_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    candidates = {
        "PHASE2_RESEARCH_REPORT.md": (input_dir / "PHASE2_RESEARCH_REPORT.md") if input_dir else None,
        "benchmark_summary_phase2.csv": (input_dir / "search" / "benchmark_summary_phase2.csv") if input_dir else None,
        "phase2_candidates.csv": (input_dir / "verification" / "phase2_candidates.csv") if input_dir else None,
        "dashboard_phase2.html": (input_dir / "dashboard_phase2.html") if input_dir else None,
    }
    # Also check flat layout under input_dir
    if input_dir:
        for fname in list(candidates.keys()):
            flat = input_dir / fname
            if flat.exists():
                candidates[fname] = flat

    for k, v in (explicit_files or {}).items():
        if v is not None:
            candidates[k] = v

    manifest_entries: dict[str, Any] = {}
    integrity_rows: list[dict[str, Any]] = []

    for fname, src in candidates.items():
        if src is not None and src.exists() and src.is_file():
            meta = copy_immutable_with_hash(src, snap_dir / fname)
            rows = int(len(pd.read_csv(src))) if fname.endswith(".csv") else None
            meta["row_count"] = rows
            meta["status"] = "FROZEN"
            manifest_entries[fname] = meta
            integrity_rows.append({"file": fname, "status": "FROZEN", "sha256": meta["sha256"], "size_bytes": meta["size_bytes"], "rows": rows})
        else:
            manifest_entries[fname] = {"status": "MISSING_INPUT", "expected_path": str(src) if src else None}
            integrity_rows.append({"file": fname, "status": "MISSING_INPUT", "sha256": None, "size_bytes": 0, "rows": None})

    # Reconcile benchmark_summary_phase2.csv and phase2_candidates.csv when present
    reconcil_rows: list[dict[str, Any]] = []
    col_checks: dict[str, Any] = {}

    bench_snap = snap_dir / "benchmark_summary_phase2.csv"
    if bench_snap.exists():
        bdf = pd.read_csv(bench_snap)
        col_checks["benchmark_summary_phase2.csv"] = {
            "rows": int(len(bdf)),
            "columns": bdf.columns.tolist(),
            "missing_required": [c for c in ("method", "protocol", "seed", "feasible_hypervolume") if c not in bdf.columns],
        }
        for (proto, method), grp in bdf.groupby(["protocol", "method"]):
            reconcil_rows.append(
                {
                    "source_ref": "benchmark_summary_phase2.csv",
                    "definition": f"{proto}:{method}:feasible_hypervolume_mean",
                    "source_value": None,
                    "recomputed_value": float(grp["feasible_hypervolume"].mean()),
                    "difference": None,
                    "status": "RECOMPUTED",
                }
            )
        # Check pooled-protocol average explanation
        for method, grp in bdf.groupby("method"):
            reconcil_rows.append(
                {
                    "source_ref": "benchmark_summary_phase2.csv",
                    "definition": f"pooled_A_and_B:{method}:feasible_hypervolume_mean",
                    "source_value": None,
                    "recomputed_value": float(grp["feasible_hypervolume"].mean()),
                    "difference": None,
                    "status": "RECOMPUTED_POOLED_PROTOCOL_NOTE",
                }
            )

    cand_snap = snap_dir / "phase2_candidates.csv"
    if cand_snap.exists():
        cdf = pd.read_csv(cand_snap)
        col_checks["phase2_candidates.csv"] = {
            "rows": int(len(cdf)),
            "unique_canonical_smiles": int(cdf["canonical_smiles"].nunique()) if "canonical_smiles" in cdf.columns else None,
            "columns": cdf.columns.tolist(),
        }
        for label, mask in [
            ("total_rows", pd.Series([True] * len(cdf))),
            ("domain_supported", cdf["domain_status"] == "supported" if "domain_status" in cdf.columns else pd.Series([False] * len(cdf))),
            ("domain_borderline", cdf["domain_status"] == "borderline" if "domain_status" in cdf.columns else pd.Series([False] * len(cdf))),
            ("domain_unsupported", cdf["domain_status"] == "unsupported" if "domain_status" in cdf.columns else pd.Series([False] * len(cdf))),
            ("pareto_feasible", cdf["pareto_feasible"].astype(bool) if "pareto_feasible" in cdf.columns else pd.Series([False] * len(cdf))),
            ("is_pareto", cdf["is_pareto"].astype(bool) if "is_pareto" in cdf.columns else pd.Series([False] * len(cdf))),
            ("supported_and_is_pareto", (cdf["domain_status"] == "supported") & cdf["is_pareto"].astype(bool) if {"domain_status", "is_pareto"} <= set(cdf.columns) else pd.Series([False] * len(cdf))),
        ]:
            reconcil_rows.append(
                {
                    "source_ref": "phase2_candidates.csv",
                    "definition": label,
                    "source_value": None,
                    "recomputed_value": int(mask.sum()),
                    "difference": None,
                    "status": "RECOMPUTED",
                }
            )

    snap_manifest = {
        "phase": 3,
        "snapshot_dir": str(snap_dir),
        "files": manifest_entries,
        "reproduction_note": (
            "Raw Phase 2 checkpoints are checked separately by reproduce_predictors.py; "
            "if absent, predictor metrics remain REPORTED_ONLY."
        ),
    }
    atomic_write_json(manifests_dir / "phase2_snapshot_manifest.json", snap_manifest)
    atomic_write_text(audits_dir / "file_integrity.csv", pd.DataFrame(integrity_rows).to_csv(index=False))
    atomic_write_json(audits_dir / "column_contract_checks.json", col_checks)
    atomic_write_text(audits_dir / "metric_reconciliation.csv", pd.DataFrame(reconcil_rows).to_csv(index=False))

    md_lines = [
        "# Phase 2 Evidence Reconciliation",
        "",
        "## File Integrity",
        *[f"- `{r['file']}`: **{r['status']}** (rows={r['rows']}, sha256={r['sha256']})" for r in integrity_rows],
        "",
        "## Protocol A vs B vs Report Reconciliation",
        "- In Phase 2 `src/molgenesis/phase2/reporting.py`, H3 grouped `feasible_hypervolume` by `method` across both Protocol A and Protocol B; Phase 3 separates protocols strictly.",
    ]
    atomic_write_text(audits_dir / "phase2_evidence_reconciliation.md", "\n".join(md_lines) + "\n")
    return snap_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze immutable Phase 2 exports and reconcile metrics.")
    parser.add_argument("--project-root", type=str, default=".", help="Project root.")
    parser.add_argument("--input-dir", type=str, default=None, help="Directory containing Phase 2 outputs.")
    parser.add_argument("--output-dir", type=str, required=True, help="Phase 3 inputs directory.")
    parser.add_argument("--report", type=str, default=None, help="Explicit path to PHASE2_RESEARCH_REPORT.md")
    parser.add_argument("--benchmark-csv", type=str, default=None, help="Explicit path to benchmark_summary_phase2.csv")
    parser.add_argument("--candidates-csv", type=str, default=None, help="Explicit path to phase2_candidates.csv")
    parser.add_argument("--dashboard-html", type=str, default=None, help="Explicit path to dashboard_phase2.html")
    args = parser.parse_args()

    logger = configure_logging()
    in_dir = Path(args.input_dir) if args.input_dir else None
    explicit = {
        "PHASE2_RESEARCH_REPORT.md": Path(args.report) if args.report else None,
        "benchmark_summary_phase2.csv": Path(args.benchmark_csv) if args.benchmark_csv else None,
        "phase2_candidates.csv": Path(args.candidates_csv) if args.candidates_csv else None,
        "dashboard_phase2.html": Path(args.dashboard_html) if args.dashboard_html else None,
    }
    res = freeze_and_reconcile_phase2(in_dir, Path(args.output_dir), explicit)
    logger.info("Phase 2 freeze & reconciliation complete: %s", {k: v["status"] for k, v in res["files"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
