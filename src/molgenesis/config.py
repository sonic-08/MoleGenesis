"""Configuration loading, validation, hashing, and CLI overrides."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = (
    "profile",
    "seed",
    "seeds",
    "data",
    "chemistry",
    "features",
    "baseline",
    "gnn",
    "uncertainty",
    "vae",
    "search",
    "runtime",
)


class ConfigError(ValueError):
    """Raised when configuration is missing, malformed, or invalid."""


def _require_key(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Missing required key '{key}' in {context}")
    return mapping[key]


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate configuration structure, types, and scientific/resource bounds."""
    if not isinstance(cfg, dict):
        raise ConfigError("Configuration root must be a YAML mapping/dict.")

    for section in REQUIRED_SECTIONS:
        if section not in cfg:
            raise ConfigError(f"Missing required top-level section '{section}'.")

    if not isinstance(cfg["seed"], int):
        raise ConfigError("'seed' must be an integer.")
    seeds = cfg["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) for s in seeds):
        raise ConfigError("'seeds' must be a non-empty list of integers.")

    data = cfg["data"]
    if not isinstance(data, dict):
        raise ConfigError("'data' must be a mapping.")
    fractions = _require_key(data, "split_fractions", "data")
    if not isinstance(fractions, list) or len(fractions) != 3:
        raise ConfigError("'data.split_fractions' must be a 3-element list [train, val, test].")
    if any(not isinstance(x, (int, float)) or x <= 0 for x in fractions):
        raise ConfigError("'data.split_fractions' entries must be positive numbers.")
    if abs(sum(fractions) - 1.0) > 1e-4:
        raise ConfigError(f"'data.split_fractions' must sum to 1.0, got {sum(fractions):.6f}.")

    max_tokens = _require_key(data, "max_tokens", "data")
    if not isinstance(max_tokens, int) or max_tokens < 8:
        raise ConfigError("'data.max_tokens' must be an integer >= 8.")

    gnn = cfg["gnn"]
    for key in ("hidden_dim", "message_steps", "batch_size", "max_epochs", "patience", "ensemble_size"):
        val = _require_key(gnn, key, "gnn")
        if not isinstance(val, int) or val < 1:
            raise ConfigError(f"'gnn.{key}' must be an integer >= 1.")

    vae = cfg["vae"]
    for key in ("embedding_dim", "hidden_dim", "latent_dim", "batch_size", "max_epochs"):
        val = _require_key(vae, key, "vae")
        if not isinstance(val, int) or val < 1:
            raise ConfigError(f"'vae.{key}' must be an integer >= 1.")

    uncertainty = cfg["uncertainty"]
    alpha = _require_key(uncertainty, "alpha", "uncertainty")
    if not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
        raise ConfigError("'uncertainty.alpha' must be in (0, 1).")

    search = cfg["search"]
    for key in ("population_size", "evaluation_budget"):
        val = _require_key(search, key, "search")
        if not isinstance(val, int) or val < 1:
            raise ConfigError(f"'search.{key}' must be an integer >= 1.")

    runtime = cfg["runtime"]
    device = _require_key(runtime, "device", "runtime")
    if device not in ("auto", "cpu", "cuda"):
        raise ConfigError(f"'runtime.device' must be auto|cpu|cuda, got {device!r}.")

    return cfg


def load_config(
    config_path: str | Path,
    seed_override: int | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Load YAML configuration, apply CLI overrides, and validate."""
    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {path}: {exc}") from exc

    cfg = copy.deepcopy(raw)
    if not isinstance(cfg, dict):
        raise ConfigError(f"Configuration in {path} must be a mapping.")

    if seed_override is not None:
        cfg["seed"] = int(seed_override)
    if device_override is not None:
        cfg.setdefault("runtime", {})
        cfg["runtime"]["device"] = str(device_override)

    return validate_config(cfg)


def config_hash(cfg: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a configuration dict."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def save_resolved_config(cfg: dict[str, Any], path: str | Path) -> Path:
    """Write resolved configuration to YAML atomically."""
    from molgenesis.artifacts import atomic_write_text

    target = Path(path)
    content = yaml.safe_dump(cfg, sort_keys=False)
    atomic_write_text(target, content)
    return target
