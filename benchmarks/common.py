"""File integrity, machine metadata, and non-executable numerical caches."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from blindspot.core import Int


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(path: Path, url: str, expected: str, limit: int = 1_500_000_000) -> Path:
    """Fetch a public, digest-pinned input. Never execute downloaded code."""
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            part = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=90) as src, part.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    if dst.tell() + len(chunk) > limit:
                        raise ValueError("download exceeds size limit")
                    dst.write(chunk)
            if file_digest(part) != expected:
                raise ValueError(f"download digest mismatch for {path.name}")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
    if file_digest(path) != expected:
        raise ValueError(f"local digest mismatch for {path.name}, move it away before downloading")
    return path


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, path)


def deduplicate(content: Sequence[str], split: Int) -> Int:
    """Prefer official evaluation over training, then retain first in original order."""
    if len(content) != len(split):
        raise ValueError("unaligned content IDs and splits")
    chosen: dict[str, int] = {}
    for i, digest in enumerate(content):
        if digest not in chosen or split[i] > split[chosen[digest]]:
            chosen[digest] = i
    return np.asarray(sorted(chosen.values()), dtype=np.int64)


def save_arrays(directory: Path, **arrays: np.ndarray) -> dict[str, dict[str, Any]]:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, arr in arrays.items():
        if arr.dtype.kind not in "biufSU" or (arr.dtype.kind == "f" and not np.isfinite(arr).all()):
            raise ValueError("only finite numeric and fixed-width string arrays are accepted")
        path = directory / f"{name}.npy"
        with path.with_suffix(".pending").open("wb") as stream:
            np.save(stream, arr, allow_pickle=False)
        os.replace(path.with_suffix(".pending"), path)
        manifest[name] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": file_digest(path),
        }
    return manifest


def peak_mib() -> float:
    import resource

    native = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(native / (1024**2 if sys.platform == "darwin" else 1024))


def environment() -> dict[str, Any]:
    versions = {}
    for package in [
        "numpy",
        "scipy",
        "torch",
        "torchvision",
        "transformers",
        "sentence-transformers",
        "Pillow",
        "scikit-learn",
        "matplotlib",
        "threadpoolctl",
        "psutil",
    ]:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return {
        "system": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.release(),
        "arch": platform.machine(),
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "python": platform.python_version(),
        "packages": versions,
        "threads": {
            k: os.environ.get(k)
            for k in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }
