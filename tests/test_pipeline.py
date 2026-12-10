"""End-to-end synthetic fixture integration test for the MOLGENESIS pipeline."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml


def _write_synthetic_raw_data(workdir: Path) -> None:
    raw = workdir / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    esol_smiles = [
        "CCO", "CCCO", "CCCCO", "CCCCCO", "CC(C)O", "CC(=O)O", "CCC(=O)O",
        "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "CCc1ccccc1",
        "c1ccncc1", "Cc1ccncc1", "Oc1ccncc1", "C1CCCCC1", "CC1CCCCC1",
        "OC1CCCCC1", "c1ccc2ccccc2c1", "Cc1ccc2ccccc2c1", "Oc1ccc2ccccc2c1",
        "CCNCC", "CCOCC", "CC(=O)N", "CCC(=O)N", "c1ccc(O)cc1", "c1ccc(N)cc1",
        "c1ccc(Cl)cc1", "c1ccc(F)cc1", "c1ccoc1",
    ]
    esol_df = pd.DataFrame(
        {
            "Compound ID": [f"syn_esol_{i}" for i in range(len(esol_smiles))],
            "smiles": esol_smiles,
            "measured log solubility in mols per litre": [-0.3 * i for i in range(len(esol_smiles))],
        }
    )
    esol_df.to_csv(raw / "esol.csv", index=False)

    moses_smiles = esol_smiles[:15] + [
        "CC(C)CC", "CCCCCCC", "c1cncnc1", "CC(=O)OC", "CCC(=O)OC",
        "c1ccc(C)cc1", "c1ccc(OC)cc1", "C1CCNCC1", "C1CCOCC1", "CC(N)C(=O)O",
    ]
    pd.DataFrame({"SMILES": moses_smiles}).to_csv(raw / "moses.csv", index=False)


def test_synthetic_end_to_end_pipeline(tmp_path: Path) -> None:
    workdir = tmp_path / "smoke_work"
    _write_synthetic_raw_data(workdir)

    cfg = yaml.safe_load(Path("configs/smoke.yaml").read_text(encoding="utf-8"))
    cfg["data"]["tasks"] = ["esol"]
    cfg["data"]["generator_limit"] = 25
    cfg["data"]["min_calibration_samples"] = 3
    cfg["vae"]["eval_samples"] = 16
    cfg["search"]["evaluation_budget"] = 12
    cfg["search"]["population_size"] = 6

    cfg_path = tmp_path / "synthetic_smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    cmd = [
        sys.executable,
        "scripts/run_pipeline.py",
        "--config",
        str(cfg_path),
        "--workdir",
        str(workdir),
        "--device",
        "cpu",
        "--from-stage",
        "prepare_data",
        "--to-stage",
        "export_html",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pipeline failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    run_id = (workdir / "runs" / "LATEST_RUN_ID").read_text(encoding="utf-8").strip()
    run_dir = workdir / "runs" / run_id
    assert (run_dir / "report.md").exists()
    assert (run_dir / "dashboard.html").exists()
    assert (run_dir / "discovery" / "candidates.csv").exists()
    assert (run_dir / "benchmark" / "summary.csv").exists()
