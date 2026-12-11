"""Phase 3 atomic checkpointing with RNG state preservation and hash-mismatch refusal."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from molgenesis.artifacts import atomic_torch_save


def capture_all_rng_states() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_all_rng_states(states: dict[str, Any]) -> None:
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states:
        torch.set_rng_state(states["torch"])
    if states.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def save_search_checkpoint(
    ckpt_path: str | Path,
    state: dict[str, Any],
    contract_hashes: dict[str, str],
) -> Path:
    """Atomically save search/evaluation state with RNG states and contract hashes."""
    payload = {
        "version": "3.0.0",
        "contract_hashes": dict(contract_hashes),
        "rng_states": capture_all_rng_states(),
        "state": state,
    }
    return atomic_torch_save(payload, ckpt_path)


def load_search_checkpoint(
    ckpt_path: str | Path,
    expected_hashes: dict[str, str],
) -> dict[str, Any]:
    """Load checkpoint and refuse if any contract/model/data hash mismatches."""
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    payload = torch.load(p, map_location="cpu", weights_only=False)
    saved = payload.get("contract_hashes", {})
    for key, exp_val in expected_hashes.items():
        if saved.get(key) != exp_val:
            raise RuntimeError(
                f"Cannot resume checkpoint {p}: hash mismatch for '{key}' "
                f"(expected {exp_val!r}, found {saved.get(key)!r})."
            )
    if "rng_states" in payload:
        restore_all_rng_states(payload["rng_states"])
    return payload["state"]
