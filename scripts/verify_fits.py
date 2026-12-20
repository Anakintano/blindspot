"""Check frozen classifier fits on their declared examples without importing estimators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import entr, softmax

from scripts.verify_results import check, close, load, read, selection, verify_hash

HEAD_TOL = 1e-5
TEMP_TOL = 1e-8


def gradient(x, y, theta, l2, weights):
    """Infinity norm of the gradient of weighted log loss plus a slope penalty."""
    check(theta.shape[0] == x.shape[1] + 1 and theta.ndim == 2, "coefficient shape")
    check(len(y) == len(x) == len(weights) and np.all(weights > 0), "training rows")
    p = softmax(x @ theta[:-1] + theta[-1], axis=1)
    residual = (p - np.eye(theta.shape[1])[y]) * (weights / weights.sum())[:, None]
    slopes = residual.T @ x + l2 * theta[:-1].T
    return float(max(np.max(abs(slopes)), np.max(abs(residual.sum(0)))))


def temperature_residual(z, y, temperature):
    """Distance of the inverse-temperature derivative to the required one-sided sign."""
    check(0.01 <= temperature <= 100, "temperature outside fitted domain")
    probabilities = softmax(z / temperature, axis=1)
    slope = np.mean((probabilities * z).sum(1) - z[np.arange(len(z)), y])
    # At the upper bound of inverse temperature the slope must be nonpositive.
    if temperature == 0.01:
        return max(0.0, float(slope))
    if temperature == 100:
        return max(0.0, float(-slope))
    return abs(float(slope))


def transfer_weights(membership, rows):
    check(membership.ndim == 2 and membership.shape[1] == len(rows), "membership width")
    check(np.all((membership >= 0) & (membership <= 1)), "invalid posterior")
    close(membership.sum(1), np.ones(len(membership)), "posterior mass")
    weights = np.ones(len(membership))
    for j, row in enumerate(rows):
        check(j == row["group"], "component order")
        if row["status"] == "confirmed":
            n = row["n"]
            excess = max(0, row["errors"] / n - row["complement"])
            weights += 3 * membership[:, j] * excess * n / (n + 20)
    return weights


def declared_roles(split, cfg, seed):
    """Reconstruct the prescribed permutation in source row order, independent of saved IDs."""
    rng = np.random.default_rng(seed)
    tr = rng.permutation(np.where(split == 0)[0])
    val = rng.permutation(np.where(split == 1)[0])
    a, c = cfg["initial"], cfg["calibration"]
    b, d = a + cfg["tune"], c + cfg["discovery"]
    return {
        "initial": tr[:a],
        "tune": tr[a:b],
        "pool": tr[b:],
        "calibration": val[:c],
        "discovery": val[c:d],
        "confirmation": val[d:],
        "test": np.where(split == 2)[0],
    }


def simple_policies(p, pool_ids, raw, seed, budget):
    random = np.random.default_rng(seed).permutation(pool_ids)[:budget]
    np.testing.assert_array_equal(random, raw["random_ids"])
    close(raw["random_scores"], np.full(budget, 1 / len(pool_ids)), "uniform probability")
    ordered = np.sort(p, axis=1)
    utilities = {
        "entropy": entr(p).sum(1) / np.log(p.shape[1]),
        "margin": 1 - (ordered[:, -1] - ordered[:, -2]),
    }
    lookup = {i: j for j, i in enumerate(pool_ids)}
    for name, u in utilities.items():
        selected = [lookup[i] for i in raw[name + "_ids"]]
        # Equal utilities may lead to different orders on another math library.
        close(u[selected], np.sort(u)[::-1][:budget], name + " utility order")
        close(u[selected], raw[name + "_scores"], name + " saved scores")


def check_seed(directory, cfg, seed, ids, split, features, labels, trace):
    roles = declared_roles(split, cfg, seed)
    base, original, _ = load(directory / "audit", seed)
    doc, raw, _ = load(directory / "acquisition", seed)
    for role, positions in roles.items():
        np.testing.assert_array_equal(original[role + "_ids"], ids[positions])
    initial, pool, cal = roles["initial"], roles["pool"], roles["calibration"]
    check(len(np.unique(ids)) == len(ids), "source IDs must be unique")
    lookup = {value: index for index, value in enumerate(ids)}
    b = cfg["primary_budget"]
    theta = original["parameters"]
    z = features[pool] @ theta[:-1] + theta[-1]
    simple_policies(
        softmax(z / base["temperature"], axis=1), ids[pool], raw, seed, max(cfg["budgets"])
    )
    fit_records = {}

    def check_head(name, positions, params, record, weights=None):
        check(len(np.unique(positions)) == len(positions), "training row repeated")
        check(not np.isin(positions, roles["test"]).any(), "test row used for training")
        if weights is None:
            weights = np.ones(len(positions))
        norm = gradient(features[positions], labels[positions], params, cfg["l2"], weights)
        check(norm < HEAD_TOL, f"{directory.name} {seed} {name} gradient {norm}")
        entry = {"n": len(positions), "gradient_inf": norm}
        if "temperature" in record:
            logits = features[cal] @ params[:-1] + params[-1]
            value = temperature_residual(logits, labels[cal], record["temperature"])
            check(value < TEMP_TOL, f"{directory.name} {seed} {name} calibration residual {value}")
            entry["temperature_residual"] = value
        fit_records[name] = entry

    def augmented(query):
        selection(query, ids[pool], len(query))
        return np.concatenate([initial, np.asarray([lookup[i] for i in query], dtype=int)])

    expected = {"initial_0", f"class_{b}", f"slice_{b}"} | {
        f"{method}_{budget}" for method in cfg["methods"] for budget in cfg["budgets"]
    }
    check(set(doc["models"]) == expected, "missing or extra acquisition model")
    for name, model in doc["models"].items():
        policy, count = name.rsplit("_", 1)
        count = int(count)
        source = "failure" if policy in ("class", "slice") else policy
        idx = initial if not count else augmented(raw[source + "_ids"][:count])
        check(len(idx) == len(initial) + count, "wrong fitted count")
        weight = None
        if policy == "class":
            y = labels[idx]
            weight = 1.0 / np.bincount(y)[y]
        if policy == "slice":
            key = f"{directory.name}_{seed}"
            m = trace[key + "_membership"]
            np.testing.assert_array_equal(ids[idx], trace[key + "_ids"])
            np.testing.assert_array_equal(m[-count:].argmax(1), raw["failure_slices"][:count])
            weight = transfer_weights(m, base["discovery"]["aware"]["confirmation"])
            close(weight, trace[key + "_weights"], "training weights")
        check_head(name, idx, raw[name + "_parameters"], model, weight)

    if directory.name == "waterbirds":
        extra, v, _ = load(directory / "ablations", seed)
        for name, settings in extra["variants"].items():
            idx = augmented(v[name + "_ids"])
            check(len(idx) == len(initial) + b, "incorrect ablation budget")
            check_head("ablation_" + name, idx, v[name + "_parameters"], settings["model"])
        cost = np.concatenate(
            [
                initial,
                cal,
                roles["discovery"],
                roles["confirmation"],
                [lookup[i] for i in raw["random_ids"][:b]],
            ]
        )
        np.testing.assert_array_equal(ids[cost], v["cost_train_ids"])
        check_head("cost", cost, v["cost_parameters"], extra["cost"])
    return fit_records


def inspect(results: Path, cache: Path):
    source = results / "verification" / "transfer.npz"
    info = read(source.with_suffix(".json"))
    verify_hash(source, info["raw_sha256"])
    records = {}
    with np.load(source, allow_pickle=False) as archive:
        trace = dict(archive)
    check({k: list(v.shape) for k, v in trace.items()} == info["arrays"], "trace shape")
    for name in ("waterbirds", "cifar10", "clinc150"):
        directory = results / name
        cfg = read(directory / "config.json")
        meta = read(directory / "preparation.json")
        arrays = {}
        feature = cfg.get("features", "resnet")
        for field in ["ids", "split", "y", feature]:
            path = cache / name / (field + ".npy")
            verify_hash(path, meta["arrays"][field]["sha256"])
            arrays[field] = np.load(path, mmap_mode="r", allow_pickle=False)
        x = arrays[feature].astype(float)
        length = np.linalg.norm(x, axis=1)
        x /= np.where(length == 0, 1, length)[:, None]
        records[name] = {}
        for seed in cfg["seeds"]:
            records[name][str(seed)] = check_seed(
                directory, cfg, seed, arrays["ids"], arrays["split"], x, arrays["y"], trace
            )
    values = [r for study in records.values() for seed in study.values() for r in seed.values()]
    calibration = [r["temperature_residual"] for r in values if "temperature_residual" in r]
    return {
        "audit": "Post-study numerical verification, conditional on replayed slice memberships",
        "transfer_sha256": info["raw_sha256"],
        "thresholds": {"gradient_inf": HEAD_TOL, "temperature_residual": TEMP_TOL},
        "summary": {
            "optimization_checks": len(values),
            "temperature_checks": len(calibration),
            "max_gradient_inf": max(r["gradient_inf"] for r in values),
            "max_temperature_residual": max(calibration),
        },
        "records": records,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path(".local/data"))
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    report = inspect(args.results, args.cache)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2))
