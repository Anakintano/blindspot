"""Replay the frozen studies into a separate directory, with optional exact-array checks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def compare_records(ref: Path, run: Path) -> dict:
    """Check every stored numeric array, including local logits if present in reference."""
    files = []
    total = 0
    for path in sorted(ref.rglob("*.npz")):
        relative = path.relative_to(ref)
        with (
            np.load(path, allow_pickle=False) as a,
            np.load(run / relative, allow_pickle=False) as b,
        ):
            if sorted(a.files) != sorted(b.files):
                raise AssertionError(f"different keys in {relative}")
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k], strict=True, err_msg=f"{relative} / {k}")
                total += 1
            files.append({"path": str(relative), "arrays": len(a.files)})
    if not files:
        raise ValueError(f"no reference archives under {ref}")
    return {"archives": files, "n_arrays": total, "equal": True}


def call(module: str, *args: object, threads: int = 2) -> None:
    env = os.environ.copy()
    env.update(
        VECLIB_MAXIMUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_OFFLINE="1",
    )
    subprocess.run(
        [sys.executable, "-m", "benchmarks." + module, *map(str, args)], env=env, check=True
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(".local/data"))
    p.add_argument("--output", type=Path, default=Path(".local/replay"))
    p.add_argument(
        "--prepare",
        action="store_true",
        help="fetch public inputs if needed and regenerate embeddings",
    )
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=["waterbirds", "cifar10", "clinc150"],
        default=["waterbirds", "cifar10", "clinc150"],
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="require bitwise-value equality of reference arrays, for same-environment replay",
    )
    p.add_argument("--null", action="store_true", help="also run the 2,000 synthetic trials")
    args = p.parse_args()
    reference = Path("results")
    if args.output.resolve().is_relative_to(reference.resolve()):
        p.error("write outside results to preserve reference records")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in args.datasets:
        root = args.output / name
        if args.prepare:
            call(
                "prepare_" + name,
                "--data",
                args.data,
                "--output",
                root,
                "--device",
                args.device,
                threads=4,
            )
        for module in ["study", "intervention"] + (["ablations"] if name == "waterbirds" else []):
            call(
                module,
                "--config",
                f"experiments/{name}.json",
                "--data",
                args.data,
                "--output",
                root,
            )
        if name == "waterbirds":
            call("sensitivity", "--root", root)
            # The resource figure needs actual timings on the replay machine.
            # Only numerical study arrays enter the exact-equality check.
            call("profile", "--data", args.data, "--output", args.output / "profile")
        if name == "clinc150":
            call("semantic", "--root", root)
        if args.check:
            summary[name] = compare_records(reference / name, root)
            ref_meta = json.loads((reference / name / "preparation.json").read_text())
            current = json.loads((root / "preparation.json").read_text())
            if current["arrays"] != ref_meta["arrays"]:
                raise AssertionError(f"{name} feature-cache digest or shape mismatch")
            summary[name]["matching_cache_sha256"] = {
                key: obj["sha256"] for key, obj in current["arrays"].items()
            }
            print(f"{name} matched {summary[name]['n_arrays']} arrays", flush=True)
    if args.null:
        call("null_study", "--output", args.output / "null")
        if args.check:
            for f in ["summary.json", "trials.csv"]:
                if (reference / "null" / f).read_bytes() != (args.output / "null" / f).read_bytes():
                    raise AssertionError(f"null simulation mismatch in {f}")
            summary["null"] = {"trials": 2000, "equal": True}
    if args.check:
        (args.output / "replay.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
