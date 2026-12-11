"""Adapter utilities linking Phase 3 scripts to existing Phase 1/2 loaders and predictors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from molgenesis.config import load_config
from molgenesis.phase2.domain import ApplicabilityDomainPolicy
from molgenesis.phase2.prediction_metrics import (
    Phase2GNN,
    compute_extended_metrics,
    predict_phase2_gnn,
    tune_and_evaluate_task_phase2,
)
from molgenesis.vae import load_vae_model, train_vae_model


def load_base_config(
    path: str | Path,
    seed: int | None = None,
    device: str | None = None,
    seed_override: int | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    return load_config(
        path,
        seed_override=seed_override if seed_override is not None else seed,
        device_override=device_override if device_override is not None else device,
    )


__all__ = [
    "ApplicabilityDomainPolicy",
    "Phase2GNN",
    "compute_extended_metrics",
    "load_base_config",
    "load_vae_model",
    "predict_phase2_gnn",
    "train_vae_model",
    "tune_and_evaluate_task_phase2",
]
