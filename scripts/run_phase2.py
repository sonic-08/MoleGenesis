"""Phase 2 end-to-end orchestrator running all stages via checked subprocesses."""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path

from molgenesis.artifacts import RunManifest, resolve_run_dir
from molgenesis.config import config_hash, load_config
from molgenesis.runtime import configure_logging

PHASE2_STAGES = [
    "doctor",
    "download_data",
    "prepare_data",
    "audit_phase2",
    "tune_predictors_phase2",
    "evaluate_predictors_phase2",
    "train_generator_phase2",
    "diagnose_generator_phase2",
    "calibrate_phase2",
    "benchmark_search_phase2",
    "evaluate_candidates_phase2",
    "verify_candidates_phase2",
    "ablate_phase2",
    "build_report_phase2",
    "build_dashboard_phase2",
]


def _stage_cmd(
    stage: str,
    scripts_dir: Path,
    config: str,
    workdir: str,
    device: str,
    seed: int | None,
    run_id: str,
    baseline_dir: str,
) -> list[str]:
    py = sys.executable
    if stage == "doctor":
        return [py, str(scripts_dir / "doctor.py"), "--config", config, "--workdir", workdir, "--device", device]
    if stage == "download_data":
        return [py, str(scripts_dir / "download_data.py"), "--config", config, "--workdir", workdir]
    if stage == "prepare_data":
        cmd = [py, str(scripts_dir / "prepare_data.py"), "--config", config, "--workdir", workdir]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        return cmd
    if stage == "audit_phase2":
        return [
            py,
            str(scripts_dir / "audit_phase2.py"),
            "--config",
            config,
            "--workdir",
            workdir,
            "--baseline-dir",
            baseline_dir,
            "--run-id",
            run_id,
        ]
    if stage in ("tune_predictors_phase2", "train_generator_phase2", "diagnose_generator_phase2", "benchmark_search_phase2"):
        cmd = [py, str(scripts_dir / f"{stage}.py"), "--config", config, "--workdir", workdir, "--device", device]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        return cmd
    if stage in ("calibrate_phase2", "ablate_phase2"):
        return [py, str(scripts_dir / f"{stage}.py"), "--config", config, "--workdir", workdir, "--device", device]
    if stage in ("evaluate_predictors_phase2", "evaluate_candidates_phase2", "build_report_phase2", "build_dashboard_phase2"):
        return [py, str(scripts_dir / f"{stage}.py"), "--config", config, "--workdir", workdir]
    if stage == "verify_candidates_phase2":
        return [py, str(scripts_dir / "verify_candidates_phase2.py"), "--config", config, "--workdir", workdir, "--run-id", run_id]
    raise ValueError(f"Unknown Phase 2 stage: {stage!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Orchestrate MOLGENESIS Phase 2 pipeline.")
    parser.add_argument("--config", type=str, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run ID.")
    parser.add_argument(
        "--baseline-dir",
        type=str,
        default="experiments/legacy/run_20261211_033004",
        help="Legacy run directory.",
    )
    parser.add_argument("--resume", action="store_true", help="Skip already-completed Phase 2 stages.")
    parser.add_argument("--from-stage", type=str, default=PHASE2_STAGES[0], choices=PHASE2_STAGES)
    parser.add_argument("--to-stage", type=str, default=PHASE2_STAGES[-1], choices=PHASE2_STAGES)
    args = parser.parse_args()

    s_idx = PHASE2_STAGES.index(args.from_stage)
    e_idx = PHASE2_STAGES.index(args.to_stage)
    if s_idx > e_idx:
        print(f"Invalid stage range: {args.from_stage} -> {args.to_stage}")
        return 1

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    run_id = args.run_id or dt.datetime.now(dt.timezone.utc).strftime("phase2_%Y%m%d_%H%M%S")
    run_dir = resolve_run_dir(args.workdir, run_id=run_id)
    logger = configure_logging(Path(args.workdir) / "phase2" / "logs" / "run_phase2.log")
    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=config_hash(cfg), seed=int(cfg["seed"]), device=args.device
    )

    scripts_dir = Path(__file__).resolve().parent
    selected = PHASE2_STAGES[s_idx : e_idx + 1]
    logger.info("Executing Phase 2 pipeline (%s): %s", run_id, " -> ".join(selected))

    for stage in selected:
        if args.resume and stage != "doctor" and manifest.is_stage_completed(stage):
            logger.info("Skipping completed stage '%s' (--resume).", stage)
            continue

        manifest.start_stage(stage)
        cmd = _stage_cmd(
            stage=stage,
            scripts_dir=scripts_dir,
            config=args.config,
            workdir=args.workdir,
            device=args.device,
            seed=args.seed,
            run_id=run_id,
            baseline_dir=args.baseline_dir,
        )
        logger.info("Running stage '%s': %s", stage, " ".join(cmd))
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            manifest.fail_stage(stage, f"Exited with code {proc.returncode}")
            logger.error("Phase 2 stage '%s' failed with code %d.", stage, proc.returncode)
            return proc.returncode
        manifest.complete_stage(stage)

    logger.info("Phase 2 pipeline complete. Dashboard: %s", Path(args.workdir) / "phase2" / "dashboard_phase2.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
