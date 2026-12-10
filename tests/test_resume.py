"""Unit tests for atomic writes, manifest integrity, checkpoint resume, and sync."""

from pathlib import Path

import numpy as np
import pytest
import torch

from molgenesis.artifacts import RunManifest, atomic_write_json, resolve_run_dir
from molgenesis.config import ConfigError, load_config
from molgenesis.gnn import train_gnn_member
from molgenesis.graph import smiles_to_graph
from scripts.sync_artifacts import sync_directory


def test_config_validation_rejects_malformed(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("profile: smoke\nseed: not_an_int\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_manifest_and_sync_skips_tmp(tmp_path: Path) -> None:
    wd = tmp_path / "work"
    run_dir = resolve_run_dir(wd, run_id="run_test")
    manifest = RunManifest.load_or_create(run_dir, config_hash_val="abc", seed=42, device="cpu")
    out_file = run_dir / "out.json"
    atomic_write_json(out_file, {"ok": True})
    manifest.start_stage("s1")
    manifest.complete_stage("s1", outputs={"out": out_file})
    assert manifest.is_stage_completed("s1")

    # Tampering with output invalidates stage completion check
    atomic_write_json(out_file, {"ok": False})
    assert not manifest.is_stage_completed("s1")

    # Sync skips .tmp files
    (wd / "partial.tmp.123").write_text("incomplete", encoding="utf-8")
    dst = tmp_path / "backup"
    stats = sync_directory(wd, dst)
    assert stats["skipped_temp"] == 1
    assert not (dst / "partial.tmp.123").exists()


def test_gnn_resume_and_hash_mismatch(tmp_path: Path) -> None:
    cfg = load_config("configs/smoke.yaml")
    cfg["gnn"]["max_epochs"] = 1
    graphs = [smiles_to_graph(s) for s in ["CCO", "CCCO", "c1ccccc1", "Oc1ccccc1"]]
    y = np.array([-0.5, -1.0, -2.0, -1.2])
    ckpt_dir = tmp_path / "ckpt"

    train_gnn_member(
        graphs, y, [], np.array([]), cfg, 42, ckpt_dir, torch.device("cpu"), "hashA", "splitA", resume=False
    )
    cfg["gnn"]["max_epochs"] = 2
    res2 = train_gnn_member(
        graphs, y, [], np.array([]), cfg, 42, ckpt_dir, torch.device("cpu"), "hashA", "splitA", resume=True
    )
    assert len(res2["history"]) == 2

    with pytest.raises(RuntimeError, match="mismatch"):
        train_gnn_member(
            graphs, y, [], np.array([]), cfg, 42, ckpt_dir, torch.device("cpu"), "hashB", "splitA", resume=True
        )
