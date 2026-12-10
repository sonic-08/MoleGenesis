"""Environment and dependency diagnostics for MOLGENESIS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from molgenesis.config import load_config
from molgenesis.runtime import configure_logging, get_environment_snapshot, resolve_device


def run_doctor(
    config_path: str | None = None,
    workdir: str | None = None,
    device: str = "auto",
) -> int:
    logger = configure_logging()
    logger.info("Running MOLGENESIS environment doctor...")

    if sys.version_info < (3, 10):
        logger.error("Python >= 3.10 is required, found %s", sys.version)
        return 1

    if config_path:
        try:
            load_config(config_path)
            logger.info("Config validated: %s", config_path)
        except Exception as exc:
            logger.error("Config validation failed: %s", exc)
            return 1

    snapshot = get_environment_snapshot(workdir=workdir)
    missing = [
        pkg
        for pkg in ("numpy", "pandas", "scikit-learn", "torch", "rdkit", "selfies", "pymoo", "PyYAML", "matplotlib")
        if snapshot["packages"].get(pkg) is None
    ]
    if missing:
        logger.error("Missing required packages: %s", ", ".join(missing))
        return 1

    # Verify RDKit SMILES roundtrip
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles("CCO")
        assert mol is not None and Chem.MolToSmiles(mol) == "CCO"
        logger.info("RDKit SMILES check passed.")
    except Exception as exc:
        logger.error("RDKit check failed: %s", exc)
        return 1

    # Verify PyTorch tensor operation on target device
    try:
        import torch

        target_device = resolve_device(device, allow_fallback=True)
        x = torch.ones((2, 2), device=target_device)
        y = (x + x).sum().item()
        assert y == 8.0
        logger.info("PyTorch tensor check passed on device=%s.", target_device)
    except Exception as exc:
        logger.error("PyTorch tensor check failed: %s", exc)
        return 1

    # Verify writable workdir if provided
    if workdir:
        try:
            wd = Path(workdir)
            wd.mkdir(parents=True, exist_ok=True)
            probe = wd / ".doctor_write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            logger.info("Workdir writable: %s", wd)
        except Exception as exc:
            logger.error("Workdir not writable (%s): %s", workdir, exc)
            return 1

    logger.info("Environment snapshot:\n%s", json.dumps(snapshot, indent=2))
    logger.info("Doctor check PASSED.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify MOLGENESIS runtime dependencies and environment.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path to validate.")
    parser.add_argument("--workdir", type=str, default=None, help="Optional working directory to test writability.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device to test.")
    args = parser.parse_args()
    return run_doctor(config_path=args.config, workdir=args.workdir, device=args.device)


if __name__ == "__main__":
    raise SystemExit(main())
