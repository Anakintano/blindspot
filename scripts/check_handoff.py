"""Rehearse restoring this checkout's own local release into empty directories."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.archive_release import ROOT, STEM, VERSION, digest, git, require, result_sources

DIST = ROOT / "dist"
PREFIX = f"blindspot-{VERSION}"


def restore(archive: Path, directory: Path, expected: dict[str, Path]) -> None:
    """Use names from the trusted clean checkout. Reject extra or changed ZIP entries."""
    with zipfile.ZipFile(archive) as z:
        entries = [item for item in z.infolist() if not item.is_dir()]
        require(len(entries) == len(expected), f"Wrong file count in {archive.name}")
        require({item.filename for item in entries} == set(expected), "Unexpected ZIP members")
        for item in entries:
            original = expected[item.filename]
            require(
                item.file_size == original.stat().st_size, f"Unexpected size of {item.filename}"
            )
            target = directory / item.filename
            require(target.resolve().is_relative_to(directory), "Invalid release path")
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open("xb") as handle, z.open(item) as source:
                shutil.copyfileobj(source, handle)
            require(digest(target) == digest(original), f"Changed file {item.filename}")
    print(f"Restored {len(expected)} matching files from {archive.name}", flush=True)


def check(cache: Path | None):
    commit = git("rev-parse", "HEAD")
    require(not git("status", "--porcelain"), "Use the clean packaged checkout")
    metadata = DIST / "release.json"
    manifest = json.loads(metadata.read_text())
    require(manifest["version"] == VERSION and manifest["commit"] == commit, "Wrong release")
    source = f"{PREFIX}-source.zip"
    raw = f"{PREFIX}-results-local.zip"
    backup = f"{PREFIX}-history-local.bundle"
    required = {source, f"{STEM}-py3-none-any.whl", f"{STEM}.tar.gz"}
    files = manifest["files"]
    require(required <= set(files) <= required | {raw, backup}, "Invalid release inventory")
    checksums = {}
    for name, record in files.items():
        path = DIST / name
        checksums[name] = digest(path)
        require(record == {"bytes": path.stat().st_size, "sha256": checksums[name]}, name)
    checksums[metadata.name] = digest(metadata)
    expected = "".join(f"{value}  {name}\n" for name, value in checksums.items())
    require((DIST / "SHA256SUMS").read_text() == expected, "Checksum file does not match manifest")
    paths = git("ls-tree", "-r", "--name-only", commit).splitlines()
    require(len(paths) == manifest["source_files"], "Source file count differs")
    require(not cache or raw in files, "Feature verification requires the full results bundle")
    with TemporaryDirectory() as temp:
        dst = Path(temp).resolve()
        tree = dst / PREFIX
        restore(DIST / source, dst, {f"{PREFIX}/{p}": ROOT / p for p in paths})

        def run(*args):
            subprocess.run([sys.executable, *args], cwd=tree, check=True)

        run("-m", "scripts.check_docs")
        run("scripts/verify_results.py")
        if raw in files:
            items = {p.relative_to(ROOT).as_posix(): p for p in result_sources(commit)}
            restore(DIST / raw, dst, items)
            target = dst / "results"
            extra = ["--cache", cache.resolve()] if cache else []
            run("scripts/verify_results.py", "--results", target, "--full", *extra)
            if cache:
                run("-m", "scripts.verify_fits", "--results", target, *extra)
        if backup in files:
            clone = dst / "restored"
            subprocess.run(["git", "clone", "--quiet", DIST / backup, clone], check=True)
            require(git("-C", str(clone), "rev-parse", "HEAD") == commit, "Wrong restored commit")
            require(not git("-C", str(clone), "status", "--porcelain"), "Dirty restored checkout")
            git("-C", str(clone), "fsck", "--strict", "--full")
            require(
                git("-C", str(clone), "branch", "--show-current") == manifest["history"]["branch"]
                and int(git("-C", str(clone), "rev-list", "--count", "HEAD"))
                == manifest["history"]["commits"],
                "Restored branch or history differs",
            )
            print("Restored history and checked Git objects", flush=True)
    print(f"Release {VERSION} verified at {commit}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--cache", type=Path, help="also verify fitted objectives using local features"
    )
    check(cli.parse_args().cache)
