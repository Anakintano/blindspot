"""Assemble local deliverables from a reviewed, clean checkout. Never publish them."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from scripts.check_dist import ROOT, STEM, VERSION, inspect_sdist, inspect_wheel, require


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source_archive(path, commit):
    prefix = f"blindspot-{VERSION}/"
    paths = git("ls-tree", "-r", "--name-only", commit).splitlines()
    for name in paths:
        p = PurePosixPath(name)
        require(not p.is_absolute() and ".." not in p.parts, name)
        require(
            not any(
                v in {".git", ".local", ".blindspot", "__pycache__", "node_modules", "dist"}
                or v.startswith((".venv", ".env"))
                for v in p.parts
            ),
            name,
        )
        require(
            p.suffix not in {".pth", ".pt", ".safetensors", ".npy", ".pem", ".sqlite3", ".pyc"},
            name,
        )
        if p.suffix == ".npz":
            require(p.parts[0] == "results" and not p.name.startswith("logits-"), name)
    for key in (
        "src/blindspot/ui/index.html",
        "research/report.pdf",
        "results/tables/policies.csv",
        "results/explorer.html",
        "docs/learning-guide.md",
        "scripts/verify_results.py",
    ):
        require(key in paths, key)
    git("archive", "--format=zip", f"--prefix={prefix}", f"--output={path}", commit)
    with zipfile.ZipFile(path) as z:
        contents = [name.removeprefix(prefix) for name in z.namelist() if not name.endswith("/")]
        require(set(contents) == set(paths), "incomplete source archive")
        require(z.testzip() is None, "source archive CRC failed")
    return len(paths)


def result_sources(commit):
    """Enumerate the tracked study records plus verified dense-logit sidecars."""
    tracked = [
        ROOT / n for n in git("ls-tree", "-r", "--name-only", commit, "results").splitlines()
    ]
    dense = []
    for record in tracked:
        if not (record.name.startswith("seed-") and record.suffix == ".json"):
            continue
        doc = json.loads(record.read_text(encoding="utf-8"))
        if "logits_sha256" in doc:
            item = record.with_name(record.stem.replace("seed-", "logits-") + ".npz")
            require(
                item.is_file() and not item.is_symlink() and digest(item) == doc["logits_sha256"],
                str(item),
            )
            dense.append(item)
    require(len(dense) == 30, "all 30 declared per-seed logit archives are required")
    return sorted(tracked + dense)


def full_results(path, commit):
    sources = result_sources(commit)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for item in sources:
            require(item.resolve().is_relative_to(ROOT / "results"), str(item))
            info = zipfile.ZipInfo(item.relative_to(ROOT).as_posix())
            info.compress_type = (
                zipfile.ZIP_STORED if item.suffix in (".npz", ".png") else zipfile.ZIP_DEFLATED
            )
            info.external_attr = 0o600 << 16
            z.writestr(info, item.read_bytes())
    with zipfile.ZipFile(path) as z:
        require(
            len(z.namelist()) == len(sources) and z.testzip() is None,
            "invalid result archive",
        )
    path.chmod(0o600)


def history_bundle(path, commit):
    """Preserve only the checked-out branch and its ancestors in a private backup."""
    branch = git("symbolic-ref", "HEAD")
    require(branch.startswith("refs/heads/"), "a local branch is required for history backup")
    git("bundle", "create", str(path), branch, "HEAD")
    path.chmod(0o600)
    git("bundle", "verify", str(path))
    require(
        set(git("bundle", "list-heads", str(path)).splitlines())
        == {f"{commit} HEAD", f"{commit} {branch}"},
        "unexpected history references",
    )
    return {
        "branch": branch.removeprefix("refs/heads/"),
        "commits": int(git("rev-list", "--count", commit)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-logits",
        action="store_true",
        help="also create a private full-results bundle from verified local sidecars",
    )
    parser.add_argument(
        "--with-history",
        action="store_true",
        help="back up the current Git branch and its history locally (private)",
    )
    args = parser.parse_args()
    dest = ROOT / "dist"
    require(
        not git("status", "--porcelain", "--untracked-files=all"),
        "commit and review local changes first",
    )
    commit = git("rev-parse", "HEAD")
    wheel, source = dest / f"{STEM}-py3-none-any.whl", dest / f"{STEM}.tar.gz"
    inspect_wheel(wheel)
    inspect_sdist(source)
    check = [sys.executable, "scripts/verify_results.py"]
    if args.with_logits:
        check.append("--full")
    subprocess.run(check, cwd=ROOT, check=True)
    with TemporaryDirectory(dir=dest) as folder:
        tmp = Path(folder)
        archive = tmp / f"blindspot-{VERSION}-source.zip"
        n = source_archive(archive, commit)
        publish_local = [archive]
        if args.with_logits:
            raw = tmp / f"blindspot-{VERSION}-results-local.zip"
            full_results(raw, commit)
            publish_local.append(raw)
        if args.with_history:
            backup = tmp / f"blindspot-{VERSION}-history-local.bundle"
            history = history_bundle(backup, commit)
            publish_local.append(backup)
        files = [wheel, source, *publish_local]
        manifest = {
            "version": VERSION,
            "commit": commit,
            "source_files": n,
            "files": {f.name: {"bytes": f.stat().st_size, "sha256": digest(f)} for f in files},
        }
        if args.with_history:
            manifest["history"] = history
        info = tmp / "release.json"
        info.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        sums = tmp / "SHA256SUMS"
        sums.write_text(
            "".join(f"{digest(p)}  {p.name}\n" for p in [*files, info]), encoding="utf-8"
        )
        require(
            git("rev-parse", "HEAD") == commit and not git("status", "--porcelain"),
            "source changed while archiving",
        )
        for p in [*publish_local, info, sums]:
            p.replace(dest / p.name)
    print(f"Local archives checked at {commit} · {n} source files")


if __name__ == "__main__":
    main()
