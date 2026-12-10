"""Runtime utilities: deterministic seeding, device selection, logging, and environment snapshot."""

from __future__ import annotations

import datetime as dt
import importlib.metadata
import logging
import os
import platform
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def configure_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure root logger for molgenesis scripts."""
    logger = logging.getLogger("molgenesis")
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def set_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto", allow_fallback: bool = True) -> torch.device:
    """Resolve torch.device from 'auto'|'cpu'|'cuda'."""
    req = requested.lower().strip()
    if req not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported device option: {requested!r}. Use auto|cpu|cuda.")

    if req == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")

    if req == "cuda" and not allow_fallback:
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")

    if req == "cuda":
        logging.getLogger("molgenesis").warning(
            "CUDA requested but not available; falling back to CPU."
        )
    return torch.device("cpu")


def get_git_revision(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Return git commit hash and dirty status if inside a git repository."""
    cwd = str(repo_root or Path.cwd())
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return {"commit": commit, "dirty": bool(status)}
    except Exception:
        return {"commit": None, "dirty": None}


def get_package_versions() -> dict[str, str | None]:
    """Collect installed versions of core scientific dependencies."""
    packages = [
        "molgenesis",
        "numpy",
        "pandas",
        "scikit-learn",
        "torch",
        "rdkit",
        "selfies",
        "pymoo",
        "PyYAML",
        "matplotlib",
        "requests",
        "gradio",
        "pytest",
    ]
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def get_disk_space_gb(path: str | Path) -> dict[str, float]:
    """Return total, used, and free disk space in GB for the filesystem of path."""
    target = Path(path)
    probe = target if target.exists() else target.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    gb = 1024.0 ** 3
    return {
        "total_gb": round(usage.total / gb, 2),
        "used_gb": round(usage.used / gb, 2),
        "free_gb": round(usage.free / gb, 2),
    }


def get_environment_snapshot(workdir: str | Path | None = None) -> dict[str, Any]:
    """Capture hardware, OS, Python, package versions, and git revision."""
    cuda_available = torch.cuda.is_available()
    gpu_info: dict[str, Any] = {"cuda_available": cuda_available}
    if cuda_available:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        gpu_info.update(
            {
                "device_count": torch.cuda.device_count(),
                "device_name": props.name,
                "total_memory_gb": round(props.total_memory / (1024.0 ** 3), 2),
                "cuda_version": torch.version.cuda,
            }
        )

    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu_info,
        "packages": get_package_versions(),
        "git": get_git_revision(),
        "disk": get_disk_space_gb(workdir or Path.cwd()),
    }
