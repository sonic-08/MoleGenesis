"""Phase 3 end-to-end orchestrator running stages via checked subprocesses."""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path

from molgenesis.phase3.chemistry_identity import ChemistryIdentityPolicy
from molgenesis.phase3.objectives import ObjectivesV3
from molgenesis.phase3.provenance import Phase3Registry, load_yaml_dict
from molgenesis.phase3.risk_policy import RiskPolicyV3
from molgenesis.runtime import configure_logging


def _run_cmd(cmd: list[str], logger) -> int:
    logger.info("Executing: %s", " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Orchestrate MOLGENESIS Phase 3 pipeline.")
    parser.add_argument("--config", type=str, required=True, help="Phase 3 YAML config.")
    parser.add_argument("--output-dir", type=str, required=True, help="Phase 3 output root directory.")
    parser.add_argument("--phase2-dir", type=str, default=None, help="Existing Phase 2 outputs dir.")
    parser.add_argument("--data-dir", type=str, default=None, help="Workdir containing data/ and splits/.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Phase 2 checkpoints root.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--external-lookup", action="store_true", help="Enable online PubChem lookup.")
    args = parser.parse_args()

    logger = configure_logging()
    cfg = load_yaml_dict(args.config)
    obj_cfg = load_yaml_dict(cfg["objective_config"])
    pol_cfg = load_yaml_dict(cfg["policy_config"])
    bench_cfg = load_yaml_dict(cfg["benchmark_config"])

    obj_v3 = ObjectivesV3(obj_cfg, pol_cfg)
    risk_pol = RiskPolicyV3.from_configs(pol_cfg, obj_cfg)
    id_pol = ChemistryIdentityPolicy.from_policy_config(pol_cfg)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or dt.datetime.now(dt.timezone.utc).strftime("phase3_%Y%m%d_%H%M%S")

    reg = Phase3Registry.create_or_load(
        output_root=out_root,
        run_id=run_id,
        profile=str(cfg["profile"]),
        seeds=[int(s) for s in cfg["seeds"]],
        objective_hash=obj_v3.objective_hash(),
        risk_policy_hash=risk_pol.policy_hash(),
        identity_policy_hash=id_pol.policy_hash(),
        budget_contract=bench_cfg["profiles"][cfg["profile"]],
        resume=args.resume,
    )

    py = sys.executable
    p3_scripts = Path(__file__).resolve().parent
    p2_dir = Path(args.phase2_dir) if args.phase2_dir else out_root / "inputs" / "phase2_snapshot"
    data_dir = Path(args.data_dir) if args.data_dir else p2_dir.parent
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else p2_dir / "checkpoints"

    # 1. Doctor
    rc = _run_cmd([py, str(p3_scripts / "doctor.py"), "--project-root", ".", "--output-dir", str(out_root / "doctor"), "--device", args.device], logger)
    if rc != 0:
        reg.record_stage("doctor", "failed")
        reg.finalize("failed")
        return rc
    reg.record_stage("doctor", "complete", {"doctor": out_root / "doctor" / "doctor_phase3.json"})

    # 2. Freeze Phase 2
    cmd_freeze = [py, str(p3_scripts / "freeze_phase2.py"), "--project-root", ".", "--output-dir", str(out_root / "inputs")]
    if args.phase2_dir:
        cmd_freeze.extend(["--input-dir", args.phase2_dir])
    rc = _run_cmd(cmd_freeze, logger)
    if rc != 0:
        reg.record_stage("freeze_phase2", "failed")
        reg.finalize("failed")
        return rc
    reg.record_stage("freeze_phase2", "complete", {"snapshot_manifest": out_root / "manifests" / "phase2_snapshot_manifest.json"})

    # 3. Data & split audit (when splits exist)
    if (data_dir / "splits").exists():
        rc = _run_cmd([py, str(p3_scripts / "audit_data.py"), "--config", args.config, "--data-dir", str(data_dir), "--output-dir", str(out_root / "audits")], logger)
        if rc != 0:
            reg.record_stage("audit_data", "failed")
            reg.finalize("failed")
            return rc
        reg.record_stage("audit_data", "complete", {"split_integrity": out_root / "audits" / "split_integrity_phase3.json"})

    # 4. Candidate & objective audits if Phase 2 candidates snapshot exists
    cand_snap = out_root / "inputs" / "phase2_snapshot" / "phase2_candidates.csv"
    if cand_snap.exists():
        _run_cmd([py, str(p3_scripts / "audit_candidates.py"), "--candidates", str(cand_snap), "--config", args.config, "--output-dir", str(out_root / "audits")], logger)
        _run_cmd([py, str(p3_scripts / "audit_objectives.py"), "--candidates", str(cand_snap), "--objective-config", cfg["objective_config"], "--policy", cfg["policy_config"], "--output-dir", str(out_root / "audits")], logger)

    # 5. Predictor reproduction & calibration
    rc_pred = _run_cmd([py, str(p3_scripts / "reproduce_predictors.py"), "--config", args.config, "--checkpoint-dir", str(ckpt_dir), "--splits-dir", str(data_dir / "splits"), "--output-dir", str(out_root / "predictions"), "--device", args.device], logger)
    if rc_pred != 0 and not bool(cfg.get("allow_missing_checkpoints", False)):
        reg.record_stage("reproduce_predictors", "failed", note="Missing Phase 2 checkpoints")
        reg.finalize("partial")
        return rc_pred
    reg.record_stage("reproduce_predictors", "complete" if rc_pred == 0 else "complete_with_limitations", {"repro_status": out_root / "predictions" / "reproduction_status.json"})

    _run_cmd([py, str(p3_scripts / "calibration_study.py"), "--config", args.config, "--predictions-dir", str(out_root / "predictions"), "--splits-dir", str(data_dir / "splits"), "--output-dir", str(out_root / "calibration")], logger)

    # 6. Optimizer benchmark (when Phase 2 artifacts exist)
    if (p2_dir / "checkpoints" / "generator" / "best_phase2_vae.pt").exists():
        cmd_bench = [py, str(p3_scripts / "benchmark_optimizers.py"), "--config", cfg["benchmark_config"], "--phase3-config", args.config, "--profile", cfg["profile"], "--phase2-dir", str(p2_dir), "--data-dir", str(data_dir), "--output-dir", str(out_root / "search"), "--device", args.device]
        if args.resume:
            cmd_bench.append("--resume")
        rc_b = _run_cmd(cmd_bench, logger)
        if rc_b != 0:
            reg.record_stage("benchmark_optimizers", "failed")
            reg.finalize("failed")
            return rc_b
        reg.record_stage("benchmark_optimizers", "complete", {"method_seed_metrics": out_root / "search" / "method_seed_metrics.csv"})

    # 7. Shortlist, sensitivity, optional external lookup & reference validation
    cand_source = out_root / "search" / "all_candidates.csv"
    if not cand_source.exists() and cand_snap.exists():
        cand_source = cand_snap
    if cand_source.exists():
        _run_cmd([py, str(p3_scripts / "sensitivity_study.py"), "--candidates", str(cand_source), "--objective-config", cfg["objective_config"], "--policy", cfg["policy_config"], "--output-dir", str(out_root / "audits")], logger)
        _run_cmd([py, str(p3_scripts / "shortlist.py"), "--config", cfg["policy_config"], "--objective-config", cfg["objective_config"], "--candidates", str(cand_source), "--splits-dir", str(data_dir / "splits"), "--output-dir", str(out_root / "shortlist"), "--run-id", run_id], logger)
        prio_p = out_root / "shortlist" / "validation_priority.csv"
        if prio_p.exists():
            cmd_ext = [py, str(p3_scripts / "lookup_external.py"), "--shortlist", str(prio_p), "--config", cfg["external_config"], "--output-dir", str(out_root / "external_evidence")]
            if not args.external_lookup:
                cmd_ext.append("--offline")
            _run_cmd(cmd_ext, logger)
            _run_cmd([py, str(p3_scripts / "validate_references.py"), "--config", args.config, "--shortlist", str(prio_p), "--splits-dir", str(data_dir / "splits"), "--output-dir", str(out_root / "external_evidence")], logger)

    # 8. Reports & offline dashboard
    _run_cmd([py, str(p3_scripts / "generate_research_report.py"), "--config", args.config, "--run-root", str(out_root), "--output-dir", str(out_root / "reports")], logger)
    _run_cmd([py, str(p3_scripts / "make_dashboard.py"), "--run-root", str(out_root), "--output", str(out_root / "reports" / "dashboard_phase3.html")], logger)

    reg.finalize("complete")
    logger.info("Phase 3 pipeline finished. Dashboard: %s", out_root / "reports" / "dashboard_phase3.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
