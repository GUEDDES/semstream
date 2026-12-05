"""Run manifest recording git state, configuration/data hashes, versions, and hardware."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict

from semstream.io.hashing import sha256_file

TRACKED_LIBRARIES = (
    "semstream",
    "rdflib",
    "pyshacl",
    "jsonschema",
    "pydantic",
    "numpy",
    "scipy",
    "pandas",
    "statsmodels",
    "torch",
    "transformers",
    "peft",
    "bitsandbytes",
    "accelerate",
    "datasets",
    "lm-format-enforcer",
    "llguidance",
    "outlines",
)


class RunManifest(BaseModel):
    """Immutable provenance record written at the start/end of every experimental run."""

    model_config = ConfigDict(extra="forbid")

    study_id: str
    arm_id: str
    model_id: str
    seed: int
    git_commit: str
    git_dirty: bool
    config_hashes: dict[str, str]
    data_hashes: dict[str, str]
    library_versions: dict[str, str]
    platform_info: str
    gpu_name: Optional[str]
    started_at_utc: str
    finished_at_utc: Optional[str] = None


def get_git_state(repo_root: Path) -> tuple[str, bool]:
    """Return `(commit_sha, is_dirty)` for `repo_root`, or `('unknown', True)` outside git."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return commit, bool(status)
    except Exception:
        return "unknown", True


def get_library_versions() -> dict[str, str]:
    """Collect Python version and installed versions of tracked dependencies."""
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in TRACKED_LIBRARIES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def get_gpu_name() -> Optional[str]:
    """Return GPU device name without forcing heavy torch import if nvidia-smi is available."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_run_manifest(
    *,
    repo_root: Path,
    study_id: str,
    arm_id: str,
    model_id: str,
    seed: int,
    config_paths: dict[str, Path],
    data_hashes: dict[str, str],
) -> RunManifest:
    """Build a RunManifest with verified file hashes and live environment metadata."""
    commit, dirty = get_git_state(repo_root)
    config_hashes = {name: sha256_file(path) for name, path in sorted(config_paths.items())}
    return RunManifest(
        study_id=study_id,
        arm_id=arm_id,
        model_id=model_id,
        seed=seed,
        git_commit=commit,
        git_dirty=dirty,
        config_hashes=config_hashes,
        data_hashes=dict(sorted(data_hashes.items())),
        library_versions=get_library_versions(),
        platform_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
        gpu_name=get_gpu_name(),
        started_at_utc=utc_now_iso(),
    )
