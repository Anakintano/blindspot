"""Compare the JSON records of a complete reference-environment replay."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

STUDIES = ("waterbirds", "cifar10", "clinc150", "null")
MEASUREMENTS = {
    "calibration_seconds",
    "elapsed_seconds",
    "fit_validate_seconds",
    "max_sampled_mps_driver_mib",
    "peak_rss_mib",
    "process_peak_mib",
    "seconds",
    "selection_seconds",
    "stream_seconds",
    "test_inference_seconds",
    "train_seconds",
    "transfer_seconds",
}


def compare_study(reference: Path, replay: Path) -> dict:
    """Require exact scientific records apart from corrected Wilson boundaries.

    Times and memory measurements are checked for validity only. BLAS thread
    environment values can differ between the original and the subprocesses.
    All field names, list orders and other scalar values must agree.
    """
    counts: Counter[str] = Counter(exact_values=0, resource_measurements=0, thread_settings=0)
    corrections = []
    fields: list[str] = []

    def location():
        return str(rel) + "#/" + "/".join(fields)

    def compare(a, b, row=None):
        if isinstance(a, dict):
            if not isinstance(b, dict) or a.keys() != b.keys():
                raise ValueError(f"Different fields at {location()}")
            for key in sorted(a):
                fields.append(key)
                compare(a[key], b[key], a)
                fields.pop()
            return
        if isinstance(a, list):
            if not isinstance(b, list) or len(a) != len(b):
                raise ValueError(f"Different sequence at {location()}")
            for i, (old, new) in enumerate(zip(a, b, strict=True)):
                fields.append(str(i))
                compare(old, new, row)
                fields.pop()
            return
        if fields[:2] == ["environment", "threads"]:
            if not all(v is None or isinstance(v, str) for v in (a, b)):
                raise ValueError(f"Invalid thread setting at {location()}")
            counts["thread_settings"] += 1
            return
        if fields[-1] in MEASUREMENTS or fields[:1] == ["seconds_transform_inference"]:
            for value in (a, b):
                if value is None and fields[-1] == "max_sampled_mps_driver_mib":
                    continue
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid resource measurement at {location()}")
            counts["resource_measurements"] += 1
            return
        if type(a) is not type(b):
            raise ValueError(f"Different types at {location()}")
        if type(a) is float and not math.isfinite(a):
            raise ValueError(f"Nonfinite result at {location()}")
        if len(fields) >= 4 and fields[-2] == "ci" and fields[-4] in {"confirmation", "groups"}:
            bound = int(fields[-1])
            statistic = "errors" if fields[-4] == "confirmation" else "correct"
            n, hits = row["n"], row[statistic]
            if n > 0 and hits == bound * n and bound in (0, 1):
                if b != bound or not 0 <= a <= 1 or abs(a - bound) > math.ulp(1.0):
                    raise ValueError(f"Wrong Wilson boundary at {location()}")
                if a != b:
                    corrections.append(
                        {
                            "field": location(),
                            "n": n,
                            statistic: hits,
                            "original": a,
                            "corrected": b,
                        }
                    )
                    return
        if a != b:
            raise ValueError(f"Different values at {location()}")
        counts["exact_values"] += 1

    def documents(path: Path):
        return {p.relative_to(path) for p in path.rglob("*.json")}

    files = documents(reference)
    if not files or files != documents(replay):
        raise ValueError(f"Different or missing JSON documents in {reference.name}")
    for rel in sorted(files):
        compare(json.loads((reference / rel).read_bytes()), json.loads((replay / rel).read_bytes()))
    return {"files": len(files), **counts, "wilson_corrections": corrections}


def check_replay(reference: Path, replay: Path) -> dict:
    if reference.resolve() == replay.resolve():
        raise ValueError("Use a separate replay directory")
    return {key: compare_study(reference / key, replay / key) for key in STUDIES}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, default=Path("results"))
    cli.add_argument("--replay", type=Path, default=Path(".local/replay"))
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = check_replay(args.reference, args.replay)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, allow_nan=False, indent=2, sort_keys=True)
            out.write("\n")
    print(
        sum(v["files"] for v in result.values()),
        "documents,",
        sum(v["exact_values"] for v in result.values()),
        "identical values,",
        sum(len(v["wilson_corrections"]) for v in result.values()),
        "Wilson boundary corrections",
    )
