"""Atomic artifact I/O, hashing, and run manifest management."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

MANIFEST_SCHEMA_VERSION = "1.0.0"


def _temp_path_for(target: Path) -> Path:
    return target.with_name(f".{target.name}.tmp.{os.getpid()}")


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write bytes atomically using a temporary file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path_for(target)
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(path: str | Path, content: str, encoding: str = "utf-8") -> Path:
    """Write text atomically."""
    return atomic_write_bytes(path, content.encode(encoding))


def atomic_write_json(path: str | Path, obj: Any, indent: int = 2) -> Path:
    """Serialize JSON and write atomically."""
    text = json.dumps(obj, indent=indent, sort_keys=False, default=str) + "\n"
    return atomic_write_text(path, text)


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """Save a PyTorch checkpoint atomically via a temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path_for(target)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return target


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_run_dir(workdir: str | Path, run_id: str | None = None) -> Path:
    """Resolve or create the active run directory under WORKDIR/runs/<run_id>."""
    base = Path(workdir) / "runs"
    base.mkdir(parents=True, exist_ok=True)
    latest_marker = base / "LATEST_RUN_ID"

    if run_id is None:
        if latest_marker.exists():
            run_id = latest_marker.read_text(encoding="utf-8").strip()
        if not run_id:
            run_id = dt.datetime.now(dt.timezone.utc).strftime("run_%Y%m%d_%H%M%S")

    run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(latest_marker, run_id + "\n")
    return run_dir


class RunManifest:
    """Tracks stage status, provenance, input/output hashes, and errors for a run."""

    def __init__(self, manifest_path: Path, data: dict[str, Any]) -> None:
        self.path = manifest_path
        self.data = data

    @classmethod
    def load_or_create(
        cls,
        run_dir: Path,
        config_hash_val: str,
        seed: int,
        device: str,
        git_revision: str | None = None,
    ) -> "RunManifest":
        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_hash = data.get("config_hash")
            if existing_hash and existing_hash != config_hash_val:
                data.setdefault("warnings", []).append(
                    f"Config hash changed from {existing_hash[:12]} to {config_hash_val[:12]}"
                )
                data["config_hash"] = config_hash_val
            return cls(manifest_path, data)

        now = dt.datetime.now(dt.timezone.utc).isoformat()
        data = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "run_id": run_dir.name,
            "created_at": now,
            "updated_at": now,
            "config_hash": config_hash_val,
            "seed": seed,
            "device": device,
            "git_revision": git_revision,
            "stages": {},
            "warnings": [],
        }
        manifest = cls(manifest_path, data)
        manifest.save()
        return manifest

    def save(self) -> None:
        self.data["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        atomic_write_json(self.path, self.data)

    def start_stage(self, stage: str, inputs: dict[str, Any] | None = None) -> None:
        self.data["stages"][stage] = {
            "status": "running",
            "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "finished_at": None,
            "inputs": inputs or {},
            "outputs": {},
            "model_ids": [],
            "error": None,
        }
        self.save()

    def complete_stage(
        self,
        stage: str,
        outputs: dict[str, str | Path] | None = None,
        model_ids: list[str] | None = None,
    ) -> None:
        entry = self.data["stages"].setdefault(stage, {})
        hashed_outputs: dict[str, dict[str, Any]] = {}
        for name, out_path in (outputs or {}).items():
            p = Path(out_path)
            if p.exists() and p.is_file():
                hashed_outputs[name] = {
                    "path": str(p),
                    "sha256": sha256_file(p),
                    "size_bytes": p.stat().st_size,
                }
            else:
                hashed_outputs[name] = {"path": str(p), "exists": p.exists()}

        entry["status"] = "completed"
        entry["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        entry["outputs"] = hashed_outputs
        if model_ids:
            entry["model_ids"] = list(model_ids)
        entry["error"] = None
        self.save()

    def fail_stage(self, stage: str, error: str) -> None:
        entry = self.data["stages"].setdefault(stage, {})
        entry["status"] = "failed"
        entry["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        entry["error"] = str(error)
        self.save()

    def is_stage_completed(self, stage: str) -> bool:
        entry = self.data.get("stages", {}).get(stage, {})
        if entry.get("status") != "completed":
            return False
        for meta in entry.get("outputs", {}).values():
            p = Path(meta.get("path", ""))
            if not p.exists():
                return False
            expected_hash = meta.get("sha256")
            if expected_hash and p.is_file() and sha256_file(p) != expected_hash:
                return False
        return True
