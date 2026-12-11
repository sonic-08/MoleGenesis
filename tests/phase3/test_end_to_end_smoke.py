"""End-to-end synthetic CPU smoke test for Phase 2 -> Phase 3 reproduction, search, shortlist, and dashboard."""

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


def test_phase3_end_to_end_smoke(tmp_path: Path) -> None:
    wd = tmp_path / "work"
    _write_synthetic_raw(wd)

    p2_cfg = yaml.safe_load(Path("configs/phase2_smoke.yaml").read_text(encoding="utf-8"))
    p2_cfg["data"]["tasks"] = ["esol"]
    p2_cfg["data"]["generator_limit"] = 25
    p2_cfg["data"]["min_calibration_samples"] = 3
    p2_cfg["phase2"]["predictor"]["max_epochs"] = 1
    p2_cfg["phase2"]["predictor"]["ensemble_size"] = 2
    p2_cfg["phase2"]["generator"]["max_epochs"] = 1
    p2_cfg["phase2"]["generator"]["samples_eval"] = 12
    p2_cfg["phase2"]["generator"]["train_autoregressive_baseline"] = False
    p2_cfg["phase2"]["search"]["attempted_budget"] = 10
    p2_cfg["phase2"]["search"]["unique_predictor_budget"] = 8
    p2_cfg["phase2"]["search"]["population_size"] = 4
    p2_cfg["phase2"]["search"]["ablation_penalty_weights"] = [0.0]

    p2_cfg_path = tmp_path / "p2_smoke.yaml"
    p2_cfg_path.write_text(yaml.safe_dump(p2_cfg), encoding="utf-8")

    # 1. Produce tiny Phase 2 fixtures first
    r2 = subprocess.run(
        [
            sys.executable,
            "scripts/run_phase2.py",
            "--config", str(p2_cfg_path),
            "--workdir", str(wd),
            "--device", "cpu",
            "--run-id", "p2_syn",
            "--from-stage", "prepare_data",
            "--to-stage", "build_dashboard_phase2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, f"Phase 2 setup failed:\n{r2.stdout}\n{r2.stderr}"

    # 2. Run Phase 3 orchestrator against the Phase 2 fixtures
    p3_cfg = yaml.safe_load(Path("configs/phase3/smoke.yaml").read_text(encoding="utf-8"))
    p3_cfg["base_config"] = str(p2_cfg_path)
    p3_cfg_path = tmp_path / "p3_smoke.yaml"
    p3_cfg_path.write_text(yaml.safe_dump(p3_cfg), encoding="utf-8")

    p3_out = tmp_path / "p3_out"
    r3 = subprocess.run(
        [
            sys.executable,
            "scripts/phase3/run_phase3.py",
            "--config", str(p3_cfg_path),
            "--phase2-dir", str(wd / "phase2"),
            "--data-dir", str(wd),
            "--checkpoint-dir", str(wd / "phase2" / "checkpoints"),
            "--output-dir", str(p3_out),
            "--device", "cpu",
            "--run-id", "p3_syn",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r3.returncode == 0, f"Phase 3 pipeline failed:\n{r3.stdout}\n{r3.stderr}"

    assert (p3_out / "manifests" / "phase2_snapshot_manifest.json").exists()
    assert (p3_out / "predictions" / "reproduced_test_predictions_esol.csv").exists()
    assert (p3_out / "calibration" / "coverage_by_group.csv").exists()
    assert (p3_out / "search" / "method_seed_metrics.csv").exists()
    assert (p3_out / "shortlist" / "phase3_shortlist.csv").exists()
    assert (p3_out / "external_evidence" / "experimental_label_evidence.csv").exists()
    assert (p3_out / "reports" / "PHASE3_RESEARCH_REPORT.md").exists()
    assert (p3_out / "reports" / "dashboard_phase3.html").exists()
