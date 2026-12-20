"""Derive readable tables and cross-method summary statistics from per-seed artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from benchmarks.common import save_json
from benchmarks.intervention import describe

DATASETS = ("waterbirds", "cifar10", "clinc150")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarise(root: Path, output: Path):
    policy = []
    discovery = []
    grouped = []
    summary = {}
    for name in DATASETS:
        src = root / name
        cfg = read(src / "config.json")
        seeds = cfg["seeds"]
        audits = [read(src / "audit" / f"seed-{s}.json") for s in seeds]
        queries = [read(src / "acquisition" / f"seed-{s}.json") for s in seeds]
        row = {
            "counts": audits[0]["counts"],
            "seeds": seeds,
            "calibration": {},
            "discovery": {},
            "strategies": {},
            "contrasts": {},
            "resources": {},
        }
        for period in ["before", "after"]:
            row["calibration"][period] = {
                k: describe([a[period][k] for a in audits]) for k in audits[0][period]
            }
        if name == "waterbirds":
            row["training_weighted"] = describe(
                [r["performance"]["train_prevalence_weighted"] for r in audits]
            )
        for method in audits[0]["discovery"]:
            results = [audit["discovery"][method] for audit in audits]
            entry = {
                "confirmed": describe([r["n_confirmed"] for r in results]),
                "insufficient": sum(
                    c["status"] == "insufficient" for r in results for c in r["confirmation"]
                ),
                "at_cap": sum(r["converged"] is False for r in results),
            }
            for target in ["mistakes", "concept"]:
                if results[0][target] is None:
                    continue
                tp, fp, fn = [sum(r[target][k] for r in results) for k in ("tp", "fp", "fn")]
                entry[target] = {
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": tp / (tp + fp) if tp + fp else None,
                    "recall": tp / (tp + fn) if tp + fn else None,
                    "coverage": (tp + fp) / (len(results) * row["counts"]["test"]),
                }
                discovery.append(
                    {
                        "study": name,
                        "method": method,
                        "target": target,
                        "seeds": len(seeds),
                        "confirmed_mean": entry["confirmed"]["mean"],
                        "insufficient": entry["insufficient"],
                        "nonconverged": entry["at_cap"],
                        **entry[target],
                    }
                )
            row["discovery"][method] = entry
        for k in ("train_seconds", "test_inference_seconds", "elapsed_seconds", "process_peak_mib"):
            row["resources"]["audit_" + k] = describe([r[k] for r in audits])
        row["resources"]["batch_seconds"] = describe([r["elapsed_seconds"] for r in queries])
        row["resources"]["batch_peak_mib"] = max(r["process_peak_mib"] for r in queries)
        for model in queries[0]["models"]:
            method, b = model.rsplit("_", 1)
            values = [q["models"][model] for q in queries]
            entry = {
                k: describe([r[k] for r in values])
                for k in ("overall", "worst", "train_seconds", "test_inference_seconds")
            }
            entry["groups"] = {
                g: {"test_n": info["n"], **describe([r["groups"][g]["accuracy"] for r in values])}
                for g, info in values[0]["groups"].items()
            }
            row["strategies"][model] = entry
            policy.append(
                {
                    "study": name,
                    "method": method,
                    "budget": b,
                    "seeds": len(seeds),
                    **{
                        f"{k}_{suffix}": value
                        for k in ("overall", "worst")
                        for suffix, value in zip(
                            ("mean", "sd", "low", "high"),
                            [entry[k]["mean"], entry[k]["sd"], *entry[k]["ci"]],
                            strict=True,
                        )
                    },
                }
            )
            for code, stats in entry["groups"].items():
                grouped.append(
                    {
                        "study": name,
                        "method": method,
                        "budget": b,
                        "group": code,
                        "test_n": stats["test_n"],
                        "mean": stats["mean"],
                        "sd": stats["sd"],
                    }
                )
        for method in cfg["methods"] + ["class", "slice", "initial"]:
            b = cfg["primary_budget"]
            comp = method + ("_0" if method == "initial" else f"_{b}")
            row["contrasts"][method] = {
                k: describe(
                    [q["models"][f"failure_{b}"][k] - q["models"][comp][k] for q in queries]
                )
                for k in ("overall", "worst")
            }
        if name == "waterbirds":
            row["mismatches_queried"] = {
                method: describe(
                    [
                        sum(
                            q["selection"][method]["evaluated_group_counts"][
                                str(cfg["primary_budget"])
                            ][1:3]
                        )
                        for q in queries
                    ]
                )
                for method in cfg["methods"]
            }
        summary[name] = row
    table(output / "policies.csv", policy)
    table(output / "discovery.csv", discovery)
    table(output / "groups.csv", grouped)
    save_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/tables"))
    args = parser.parse_args()
    summarise(args.results, args.output)
