"""Inspect a local build without importing the installed package or executing artifacts."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
STEM = f"blindspot_audit-{VERSION}"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def paths(names):
    require(len(names) == len(set(names)), "duplicate archive member")
    for n in names:
        p = PurePosixPath(n)
        require(not p.is_absolute() and ".." not in p.parts and "\\" not in n, f"unsafe name {n}")
        require(
            not any(
                c in {".git", ".local", ".blindspot", "__pycache__", "node_modules"}
                or c.startswith((".venv", ".env"))
                for c in p.parts
            ),
            f"private path {n}",
        )
        require(
            p.suffix
            not in {
                ".pyc",
                ".pyo",
                ".sqlite3",
                ".pem",
                ".npy",
                ".npz",
                ".pt",
                ".pth",
                ".safetensors",
                ".parquet",
            },
            f"unwanted content {n}",
        )


def inspect_wheel(path):
    dist = STEM + ".dist-info"
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        paths(names)
        require(all(n.startswith(("blindspot/", dist + "/")) for n in names), "unexpected package")
        meta = BytesParser().parsebytes(archive.read(dist + "/METADATA"))
        require(meta["Name"] == PROJECT["name"] and meta["Version"] == VERSION, "metadata mismatch")
        require(meta["License-Expression"] == "MIT", "software license missing")
        require(
            set(meta.get_all("Provides-Extra", [])) == set(PROJECT["optional-dependencies"]),
            "extras mismatch",
        )
        require(
            "blindspot = blindspot.cli:main" in archive.read(dist + "/entry_points.txt").decode(),
            "missing console entry point",
        )
        for rel in ("LICENSE", "THIRD_PARTY.md"):
            require(archive.read(f"{dist}/licenses/{rel}") == (ROOT / rel).read_bytes(), rel)
        entries = list(csv.reader(io.StringIO(archive.read(dist + "/RECORD").decode())))
        require(
            {v[0] for v in entries} == set(names) and len(entries) == len(names),
            "incomplete RECORD",
        )
        for name, digest, size in entries:
            if name.endswith("/RECORD"):
                continue
            payload = archive.read(name)
            actual = (
                base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode()
            )
            require(digest == "sha256=" + actual and int(size) == len(payload), name)
        sources = [
            (ROOT / "src/blindspot", "blindspot", "**/*"),
            (ROOT / "experiments", "blindspot/benchmarks/configs", "*.json"),
            (ROOT / "benchmarks", "blindspot/benchmarks", "*.py"),
        ]
        wanted = set()
        for base, dest, glob in sources:
            for p in base.glob(glob):
                if not p.is_file() or "__pycache__" in p.parts or p.name == ".DS_Store":
                    continue
                key = dest + "/" + p.relative_to(base).as_posix()
                require(archive.read(key) == p.read_bytes(), f"stale wheel member {key}")
                wanted.add(key)
        require(
            {k for k in names if k.startswith("blindspot/")} == wanted, "unexpected wheel files"
        )
        print(f"Wheel · {len(names)} members verified · {len(wanted)} package files match source")


def inspect_sdist(path):
    with tarfile.open(path, "r:gz") as archive:
        paths(archive.getnames())
        names = set()
        for item in archive:
            require(item.isfile() or item.isdir(), f"invalid sdist member {item.name}")
            rel = PurePosixPath(item.name).relative_to(STEM).as_posix()
            if not item.isfile():
                continue
            names.add(rel)
            require(
                rel.split("/")[0]
                in {
                    ".gitignore",
                    "LICENSE",
                    "README.md",
                    "THIRD_PARTY.md",
                    "CHANGELOG.md",
                    "SECURITY.md",
                    "pyproject.toml",
                    "PKG-INFO",
                    "src",
                    "benchmarks",
                    "experiments",
                    "examples",
                    "tests",
                    "scripts",
                    "docs",
                },
                f"unexpected sdist path {rel}",
            )
            if rel != "PKG-INFO":
                require(
                    archive.extractfile(item).read() == (ROOT / rel).read_bytes(), f"stale {rel}"
                )
        for rel in (
            "LICENSE",
            "README.md",
            "pyproject.toml",
            "src/blindspot/ui/index.html",
            "benchmarks/study.py",
            "experiments/waterbirds.json",
            "tests/test_api.py",
        ):
            require(rel in names, f"missing sdist member {rel}")
        print(f"Source distribution · {len(names)} files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    directory = parser.parse_args().dist
    inspect_wheel(directory / (STEM + "-py3-none-any.whl"))
    inspect_sdist(directory / (STEM + ".tar.gz"))
