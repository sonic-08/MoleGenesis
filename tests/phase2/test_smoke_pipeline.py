"""End-to-end synthetic CPU smoke test for the complete Phase 2 pipeline."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml


def _write_synthetic_raw(workdir: Path) -> None:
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
    pd.DataFrame(
        {
            "Compound ID": [f"syn_{i}" for i in range(len(esol_smiles))],
            "smiles": esol_smiles,
            "measured log solubility in mols per litre": [-0.3 * i for i in range(len(esol_smiles))],
        }
    ).to_csv(raw / "esol.csv", index=False)
    moses_smiles = esol_smiles[:15] + [
        "CC(C)CC", "CCCCCCC", "c1cncnc1", "CC(=O)OC", "CCC(=O)OC",
        "c1ccc(C)cc1", "c1ccc(OC)cc1", "C1CCNCC1", "C1CCOCC1", "CC(N)C(=O)O",
    ]
    pd.DataFrame({"SMILES": moses_smiles}).to_csv(raw / "moses.csv", index=False)


def test_phase2_synthetic_smoke_pipeline(tmp_path: Path) -> None:
    workdir = tmp_path / "p2_smoke"
    _write_synthetic_raw(workdir)

    cfg = yaml.safe_load(Path("configs/phase2_smoke.yaml").read_text(encoding="utf-8"))
    cfg["data"]["tasks"] = ["esol"]
    cfg["data"]["generator_limit"] = 25
    cfg["data"]["min_calibration_samples"] = 3
    cfg["phase2"]["predictor"]["max_epochs"] = 1
    cfg["phase2"]["predictor"]["ensemble_size"] = 1
    cfg["phase2"]["generator"]["max_epochs"] = 1
    cfg["phase2"]["generator"]["samples_eval"] = 12
    cfg["phase2"]["generator"]["train_autoregressive_baseline"] = True
    cfg["phase2"]["search"]["attempted_budget"] = 10
    cfg["phase2"]["search"]["unique_predictor_budget"] = 8
    cfg["phase2"]["search"]["population_size"] = 4
    cfg["phase2"]["search"]["ablation_penalty_weights"] = [0.0, 0.25]

    cfg_path = tmp_path / "p2_smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    cmd = [
        sys.executable,
        "scripts/run_phase2.py",
        "--config",
        str(cfg_path),
        "--workdir",
        str(workdir),
        "--device",
        "cpu",
        "--run-id",
        "test_p2_smoke",
        "--from-stage",
        "prepare_data",
        "--to-stage",
        "build_dashboard_phase2",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Phase 2 pipeline failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    p2 = workdir / "phase2"
    assert (p2 / "PHASE2_RESEARCH_REPORT.md").exists()
    assert (p2 / "dashboard_phase2.html").exists()
    assert (p2 / "final_manifest.json").exists()
    assert (p2 / "verification" / "phase2_candidates.csv").exists()
    assert (p2 / "search" / "benchmark_summary_phase2.csv").exists()
