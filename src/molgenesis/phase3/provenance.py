"""Phase 3 provenance, YAML config loading, run registry, and immutable snapshot helpers."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from molgenesis.artifacts import atomic_write_json, atomic_write_text, sha256_file
from molgenesis.runtime import get_environment_snapshot


def load_yaml_dict(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"YAML configuration file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(data).__name__}")
    return data


def dict_hash(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def copy_immutable_with_hash(src: Path, dst: Path) -> dict[str, Any]:
    """Copy src to dst atomically and verify SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_hash = sha256_file(src)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp)
    if sha256_file(tmp) != src_hash:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 verification failed copying {src} -> {dst}")
    tmp.replace(dst)
    return {"path": str(dst), "source_path": str(src), "sha256": src_hash, "size_bytes": dst.stat().st_size}


class Phase3Registry:
    """Append-only run manifest and index registry matching Phase 3 §15.1."""

    def __init__(self, manifest_path: Path, index_csv_path: Path, record: dict[str, Any]) -> None:
        self.manifest_path = manifest_path
        self.index_csv_path = index_csv_path
        self.record = record

    @classmethod
    def create_or_load(
        cls,
        output_root: str | Path,
        run_id: str,
        profile: str,
        seeds: list[int],
        objective_hash: str,
        risk_policy_hash: str,
        identity_policy_hash: str,
        budget_contract: dict[str, Any],
        resume: bool = False,
    ) -> "Phase3Registry":
        root = Path(output_root)
        man_dir = root / "manifests"
        man_dir.mkdir(parents=True, exist_ok=True)
        man_path = man_dir / f"{run_id}_manifest.json"
        idx_path = man_dir / "run_registry_index.csv"

        if man_path.exists() and resume:
            rec = json.loads(man_path.read_text(encoding="utf-8"))
            if rec.get("objective_hash") != objective_hash or rec.get("risk_policy_hash") != risk_policy_hash:
                raise RuntimeError("Refusing to resume Phase 3 run: objective_hash or risk_policy_hash changed.")
            rec["resume_count"] = int(rec.get("resume_count", 0)) + 1
            rec["status"] = "started"
            reg = cls(man_path, idx_path, rec)
            reg.save()
            return reg

        env = get_environment_snapshot(root)
        gpu_avail = bool(env.get("gpu", {}).get("cuda_available", False))
        rec = {
            "run_id": run_id,
            "phase": 3,
            "status": "started",
            "profile": profile,
            "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "finished_at_utc": None,
            "seed": seeds,
            "resume_count": 0,
            "input_artifact_hashes": {},
            "split_hashes": {},
            "model_hashes": {},
            "generator_hash": None,
            "objective_hash": objective_hash,
            "risk_policy_hash": risk_policy_hash,
            "candidate_identity_policy_hash": identity_policy_hash,
            "software_versions": env.get("packages", {}),
            "hardware": {"cpu_count": env.get("cpu_count"), "gpu": env.get("gpu", {})},
            "colab_environment": "gpu" if gpu_avail else "cpu",
            "budget_contract": budget_contract,
            "completed_budget": {},
            "rng_checkpoint_path": None,
            "stages": {},
            "output_paths": {},
            "evidence_level": "RECOMPUTED",
            "unresolved_gates": [],
            "limitations": [],
        }
        reg = cls(man_path, idx_path, rec)
        reg.save()
        return reg

    def record_stage(
        self,
        stage: str,
        status: str,
        outputs: dict[str, str | Path] | None = None,
        note: str | None = None,
    ) -> None:
        hashed_out: dict[str, Any] = {}
        for k, v in (outputs or {}).items():
            p = Path(v)
            if p.exists() and p.is_file():
                hashed_out[k] = {"path": str(p), "sha256": sha256_file(p), "size_bytes": p.stat().st_size}
                self.record["output_paths"][k] = str(p)
            else:
                hashed_out[k] = {"path": str(p), "exists": p.exists()}
        self.record["stages"][stage] = {
            "status": status,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "outputs": hashed_out,
            "note": note,
        }
        self.save()

    def finalize(self, status: str = "complete") -> None:
        self.record["status"] = status
        self.record["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        self.save()

    def save(self) -> None:
        atomic_write_json(self.manifest_path, self.record)
        row = {
            "run_id": self.record["run_id"],
            "phase": self.record["phase"],
            "profile": self.record["profile"],
            "status": self.record["status"],
            "started_at_utc": self.record["started_at_utc"],
            "finished_at_utc": self.record["finished_at_utc"],
            "resume_count": self.record["resume_count"],
            "objective_hash": self.record["objective_hash"][:16],
            "risk_policy_hash": self.record["risk_policy_hash"][:16],
            "manifest_path": str(self.manifest_path),
        }
        if self.index_csv_path.exists():
            df = pd.read_csv(self.index_csv_path)
            df = df[df["run_id"] != self.record["run_id"]]
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])
        atomic_write_text(self.index_csv_path, df.to_csv(index=False))
