"""Synchronize workdir artifacts to/from persistent storage with SHA-256 verification."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from molgenesis.artifacts import sha256_file
from molgenesis.runtime import configure_logging


def sync_directory(source: Path, destination: Path) -> dict[str, int]:
    """Copy completed files from source to destination, skipping partial .tmp files and verifying SHA-256."""
    if not source.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source}")

    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    skipped_unchanged = 0
    skipped_temp = 0

    for root, _, files in os.walk(source):
        rel_root = Path(root).relative_to(source)
        for fname in files:
            if ".tmp." in fname or fname.endswith(".tmp"):
                skipped_temp += 1
                continue
            src_file = Path(root) / fname
            dst_file = destination / rel_root / fname
            dst_file.parent.mkdir(parents=True, exist_ok=True)

            src_hash = sha256_file(src_file)
            if dst_file.exists() and sha256_file(dst_file) == src_hash:
                skipped_unchanged += 1
                continue

            tmp_dst = dst_file.with_name(f".{dst_file.name}.tmp.{os.getpid()}")
            try:
                shutil.copy2(src_file, tmp_dst)
                if sha256_file(tmp_dst) != src_hash:
                    raise RuntimeError(f"SHA-256 verification failed copying {src_file} -> {dst_file}")
                os.replace(tmp_dst, dst_file)
                copied += 1
            except Exception:
                tmp_dst.unlink(missing_ok=True)
                raise

    return {"copied": copied, "skipped_unchanged": skipped_unchanged, "skipped_temp": skipped_temp}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync MOLGENESIS artifacts between local workdir and persistent storage."
    )
    parser.add_argument("--source", type=str, required=True, help="Source directory.")
    parser.add_argument("--destination", type=str, required=True, help="Destination directory.")
    parser.add_argument(
        "--restore",
        action="store_true",
        help="Explicitly mark this sync as restoring from persistent backup (--source) into local workdir (--destination).",
    )
    args = parser.parse_args()

    logger = configure_logging()
    mode = "RESTORE" if args.restore else "BACKUP"
    logger.info("Starting %s sync: %s -> %s", mode, args.source, args.destination)
    stats = sync_directory(Path(args.source), Path(args.destination))
    logger.info(
        "Sync complete | copied=%d | unchanged=%d | skipped_temp=%d",
        stats["copied"],
        stats["skipped_unchanged"],
        stats["skipped_temp"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
