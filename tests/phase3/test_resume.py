"""Phase 3 tests for atomic search checkpointing and hash-mismatch refusal."""

from pathlib import Path

import pytest

from molgenesis.phase3.checkpointing import load_search_checkpoint, save_search_checkpoint


def test_checkpoint_roundtrip_and_hash_mismatch(tmp_path: Path) -> None:
    ckpt = tmp_path / "search.pt"
    hashes = {"objective_hash": "abc", "risk_policy_hash": "xyz"}
    save_search_checkpoint(ckpt, {"calls": 15, "hv": 1.23}, hashes)

    loaded = load_search_checkpoint(ckpt, hashes)
    assert loaded["calls"] == 15

    with pytest.raises(RuntimeError, match="hash mismatch"):
        load_search_checkpoint(ckpt, {"objective_hash": "DIFFERENT", "risk_policy_hash": "xyz"})
