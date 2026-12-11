"""Phase 3 environment and project-root diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from molgenesis.artifacts import atomic_write_json
from molgenesis.runtime import configure_logging, get_environment_snapshot, resolve_device


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 3 Python environment, RDKit, PyTorch, and paths.")
    parser.add_argument("--project-root", type=str, default=".", help="MOLGENESIS project root.")
    parser.add_argument("--output-dir", type=str, default="experiments/phase3/doctor", help="Directory to write doctor report.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device to check.")
    args = parser.parse_args()

    logger = configure_logging()
    root = Path(args.project_root).resolve()
    if not (root / "pyproject.toml").exists():
        logger.error("Project root invalid (missing pyproject.toml): %s", root)
        return 1

    if sys.version_info < (3, 10):
        logger.error("Python >= 3.10 required.")
        return 1

    snap = get_environment_snapshot(root)
    req_pkgs = ("numpy", "pandas", "scikit-learn", "torch", "rdkit", "selfies", "pymoo", "PyYAML", "matplotlib", "requests", "pytest")
    missing = [p for p in req_pkgs if snap["packages"].get(p) is None]
    if missing:
        logger.error("Missing required packages: %s", missing)
        return 1

    # Check RDKit + MolStandardize + Torch
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    import torch

    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None
    _ = rdMolStandardize.TautomerEnumerator()
    dev = resolve_device(args.device, allow_fallback=True)
    assert (torch.ones((2, 2), device=dev) * 2.0).sum().item() == 8.0

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "project_root": str(root),
        "device_resolved": str(dev),
        "install_required": False,
        "environment": snap,
        "status": "PASSED",
    }
    atomic_write_json(out_dir / "doctor_phase3.json", report)
    logger.info("Phase 3 doctor PASSED (device=%s). Report: %s", dev, out_dir / "doctor_phase3.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
