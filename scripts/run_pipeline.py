"""Orchestrate the full MOLGENESIS pipeline via checked subprocesses."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from molgenesis.artifacts import RunManifest, resolve_run_dir
from molgenesis.config import config_hash, load_config
from molgenesis.runtime import configure_logging

STAGE_ORDER = [
    "doctor",
    "download_data",
    "prepare_data",
    "train_baseline",
    "train_gnn",
    "calibrate",
    "train_vae",
    "evaluate_vae",
    "discover",
    "benchmark",
    "report",
    "export_html",
]


def _build_stage_cmd(
    stage: str,
    scripts_dir: Path,
    config: str,
    workdir: str,
    device: str,
    seed: int | None,
    resume: bool,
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
    if stage == "train_baseline":
        cmd = [py, str(scripts_dir / "train_baseline.py"), "--config", config, "--workdir", workdir]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        return cmd
    if stage == "train_gnn":
        cmd = [py, str(scripts_dir / "train_gnn.py"), "--config", config, "--workdir", workdir, "--device", device]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        if resume:
            cmd.append("--resume")
        return cmd
    if stage == "calibrate":
        cmd = [py, str(scripts_dir / "calibrate.py"), "--config", config, "--workdir", workdir, "--device", device]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        return cmd
    if stage == "train_vae":
        cmd = [py, str(scripts_dir / "train_vae.py"), "--config", config, "--workdir", workdir, "--device", device]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        if resume:
            cmd.append("--resume")
        return cmd
    if stage == "evaluate_vae":
        cmd = [py, str(scripts_dir / "evaluate_vae.py"), "--config", config, "--workdir", workdir, "--device", device]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        return cmd
    if stage == "discover":
        cmd = [py, str(scripts_dir / "discover.py"), "--config", config, "--workdir", workdir, "--device", device]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        return cmd
    if stage == "benchmark":
        cmd = [py, str(scripts_dir / "benchmark.py"), "--config", config, "--workdir", workdir, "--device", device]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        return cmd
    if stage == "report":
        return [py, str(scripts_dir / "report.py"), "--config", config, "--workdir", workdir]
    if stage == "export_html":
        return [py, str(scripts_dir / "app.py"), "--config", config, "--workdir", workdir, "--export-html"]
    raise ValueError(f"Unknown stage: {stage!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the end-to-end MOLGENESIS pipeline.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--workdir", type=str, required=True, help="Working directory.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--resume", action="store_true", help="Resume completed/interrupted stages.")
    parser.add_argument("--from-stage", type=str, default=STAGE_ORDER[0], choices=STAGE_ORDER, help="Start stage.")
    parser.add_argument("--to-stage", type=str, default=STAGE_ORDER[-1], choices=STAGE_ORDER, help="End stage.")
    args = parser.parse_args()

    start_idx = STAGE_ORDER.index(args.from_stage)
    end_idx = STAGE_ORDER.index(args.to_stage)
    if start_idx > end_idx:
        print(f"Invalid stage range: --from-stage {args.from_stage} comes after --to-stage {args.to_stage}")
        return 1

    cfg = load_config(args.config, seed_override=args.seed, device_override=args.device)
    run_dir = resolve_run_dir(args.workdir)
    logger = configure_logging(run_dir / "logs" / "pipeline.log")
    scripts_dir = Path(__file__).resolve().parent

    manifest = RunManifest.load_or_create(
        run_dir, config_hash_val=config_hash(cfg), seed=int(cfg["seed"]), device=args.device
    )

    selected = STAGE_ORDER[start_idx : end_idx + 1]
    logger.info("Executing MOLGENESIS pipeline stages: %s", " -> ".join(selected))

    for stage in selected:
        if args.resume and stage not in ("doctor", "export_html") and manifest.is_stage_completed(stage):
            logger.info("Skipping already-completed stage '%s' (--resume).", stage)
            continue

        cmd = _build_stage_cmd(
            stage=stage,
            scripts_dir=scripts_dir,
            config=args.config,
            workdir=args.workdir,
            device=args.device,
            seed=args.seed,
            resume=args.resume,
        )
        logger.info("Running stage '%s': %s", stage, " ".join(cmd))
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            logger.error("Stage '%s' failed with exit code %d.", stage, proc.returncode)
            return proc.returncode
        # Reload manifest after subprocess updates it
        manifest = RunManifest.load_or_create(
            run_dir, config_hash_val=config_hash(cfg), seed=int(cfg["seed"]), device=args.device
        )

    logger.info("Pipeline completed successfully. Artifacts in %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
