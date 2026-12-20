"""Independent reconstruction of release metrics. Requires NumPy and SciPy, no Blindspot imports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest, fisher_exact, t


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def check(condition: object, context: str = "verification failed") -> None:
    if not condition:
        raise ValueError(context)


def close(actual, expected, context: str = "numeric comparison") -> None:
    if actual is None or expected is None:
        check(actual is expected, context)
    elif np.shape(actual) != np.shape(expected) or not np.allclose(
        actual, expected, atol=1e-11, rtol=1e-9, equal_nan=False
    ):
        raise ValueError(f"{context} differs, got {actual!r}, expected {expected!r}")


def verify_hash(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest() == expected, f"SHA-256 mismatch in {path}"
        )


class BootstrapDraws:
    """Portable per-arm hit counts. Binomial samplers can differ between NumPy versions."""

    def __init__(self, folder: Path | None = None):
        self.draws = {}
        self.replay = folder is not None
        self.seen = set()
        if folder is None:
            return
        source = folder / "bootstrap.npz"
        info = read(source.with_suffix(".json"))
        verify_hash(source, info["raw_sha256"])
        with np.load(source, allow_pickle=False) as data:
            keys, counts = data["keys"], data["counts"]
        check(keys.shape == (info["unique_contrasts"], 6) and keys.dtype.kind == "i")
        check(counts.shape == (2, info["paired_draws"]) and counts.dtype.kind == "u")
        start = 0
        for key in keys.tolist():
            key = tuple(key)
            _, n, _, m, _, repeats = key
            check(key not in self.draws and repeats > 0, "invalid bootstrap key")
            block = counts[:, start : start + repeats]
            check(block.shape[1] == repeats, "missing bootstrap draws")
            check(block[0].max() <= n and block[1].max() <= m, "invalid bootstrap counts")
            self.draws[key] = block
            start += repeats
        check(start == counts.shape[1], "unexpected bootstrap draws")

    def interval(self, seed, n, a, m, b, repeats):
        key = seed, n, a, m, b, repeats
        self.seen.add(key)
        if key not in self.draws:
            check(not self.replay, "missing reference bootstrap contrast")
            generator = np.random.default_rng(seed)
            self.draws[key] = np.stack(
                [
                    generator.binomial(n, a / n, size=repeats),
                    generator.binomial(m, b / m, size=repeats),
                ]
            )
        left, right = self.draws[key]
        return np.percentile(left / n - right / m, [2.5, 97.5])

    def save(self, folder: Path):
        folder.mkdir(exist_ok=True, parents=True)
        dest = folder / "bootstrap.npz"
        meta = dest.with_suffix(".json")
        check(not dest.exists() and not meta.exists(), "choose an empty bootstrap destination")
        keys = sorted(self.draws)
        counts = np.concatenate([self.draws[key] for key in keys], axis=1)
        check(counts.max() <= np.iinfo(np.uint16).max, "bootstrap archive needs larger counts")
        with dest.open("xb") as out:
            np.savez_compressed(
                out, keys=np.array(keys, dtype=np.int64), counts=counts.astype(np.uint16)
            )
        with dest.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        info = {
            "numpy_version": np.__version__,
            "source": "Post-study replay verified against every reported contrast endpoint",
            "key_columns": ["seed", "n", "hits", "complement_n", "complement_hits", "draws"],
            "unique_contrasts": len(keys),
            "paired_draws": counts.shape[1],
            "raw_sha256": digest,
        }
        meta.write_text(json.dumps(info, indent=2) + "\n")


def load(folder: Path, seed: int, *, full: bool = False):
    doc = read(folder / f"seed-{seed}.json")
    path = folder / f"seed-{seed}.npz"
    verify_hash(path, doc["raw_sha256"])
    with np.load(path, allow_pickle=False) as a:
        raw = dict(a)
    scores = {}
    if full:
        path = folder / f"logits-{seed}.npz"
        verify_hash(path, doc["logits_sha256"])
        with np.load(path, allow_pickle=False) as a:
            scores = dict(a)
    return doc, raw, scores


def interval(values, summary):
    a = np.array(values)
    n = len(a)
    check(n == summary["n"])
    close(a.mean(), summary["mean"], "mean")
    if n > 1:
        close(a.std(ddof=1), summary["sd"], "sample standard deviation")
        half = t.isf(0.025, n - 1) * np.sqrt(np.var(a, ddof=1) / n)
        close([np.mean(a) - half, np.mean(a) + half], summary["ci"], "Student interval")


def accuracy(y, g, pred, record):
    check(y.shape == g.shape == pred.shape)
    right = y == pred
    scores = []
    check(set(map(str, np.unique(g))) == set(record["groups"]))
    for key, r in record["groups"].items():
        selected = right[g == int(key)]
        check(r["correct"] == selected.sum() and r["n"] == len(selected), "wrong group counts")
        scores.append(float(selected.mean()))
        close(scores[-1], r["accuracy"], "group rate")
        close(
            binomtest(int(selected.sum()), len(selected)).proportion_ci(method="wilson"),
            r["ci"],
            "Wilson interval",
        )
    close(right.mean(), record["overall"], "accuracy")
    close(min(scores), record["worst"], "minimum group accuracy")


def probability_scores(z, y, record):
    for key, scale in [("before", 1.0), ("after", record["temperature"])]:
        p = softmax(z / scale, axis=1)
        r = record[key]
        good = p.argmax(1) == y
        close(good.mean(), r["accuracy"])
        close(-np.log(p[np.arange(len(y)), y]).mean(), r["nll"], "NLL")
        close(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean(), r["brier"], "Brier")
        v = p.max(1)
        bins = np.searchsorted(np.arange(1, 10) / 10, v, side="right")
        gaps = []
        for i in range(10):
            mask = bins == i
            gaps.append(abs(good[mask].sum() - v[mask].sum()))
            if "reliability_" + key in record:
                reliability = record["reliability_" + key][i]
                check(reliability["n"] == mask.sum(), "calibration bin size")
                if mask.any():
                    close(reliability["confidence"], v[mask].mean())
                    close(reliability["accuracy"], good[mask].mean())
        close(sum(gaps) / len(v), r["ece"], "ECE")


def step_down(ps):
    corrected = np.zeros(len(ps))
    high = 0.0
    for order, index in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        high = max(high, min(1.0, ps[index] * (len(ps) - order)))
        corrected[index] = high
    return corrected


def check_audit(g, v, errors, miss, target, info, cfg, counter, seed, bootstrap):
    rows = info["confirmation"]
    k = len(rows)
    check(np.all((g >= 0) & (g < k)) and np.all((v >= 0) & (v < k)))
    check(len(v) == len(errors) and len(g) == len(miss))
    ps = []
    eligible = []
    for i, r in enumerate(rows):
        part = v == i
        n, a = int(part.sum()), int(errors[part].sum())
        m, b = int((~part).sum()), int(errors[~part].sum())
        check(r["group"] == i and r["n"] == n and r["errors"] == a, "confirmation counts")
        close(r["baseline"], errors.mean())
        close(r["error_rate"], a / n if n else None)
        close(r["complement"], b / m if m else None, "complement rate")
        close(r["difference"], a / n - b / m if n and m else None)
        close(r["ci"], binomtest(a, n).proportion_ci(method="wilson") if n else None)
        interval = None
        if n and m:
            # Each simulated arm sums independent draws from its own empirical
            # distribution. Match the stored seed, then check both endpoints.
            interval = bootstrap.interval(seed + i, n, a, m, b, cfg["bootstrap"])
        close(r["difference_ci"], interval, "bootstrap interval")
        eligible.append(min(n, m) >= cfg["min_support"])
        ps.append(
            float(fisher_exact([[a, n - a], [b, m - b]], alternative="greater").pvalue)
            if eligible[-1]
            else 1.0
        )
        close(ps[-1], r["p_value"])
    flags = []
    for i, adj in enumerate(step_down(ps)):
        close(adj, rows[i]["adjusted_p"])
        status = "insufficient"
        if eligible[i]:
            status = (
                "confirmed" if adj <= cfg["alpha"] and rows[i]["difference"] > 0 else "unconfirmed"
            )
        check(rows[i]["status"] == status, "confirmation status")
        flags.append(status == "confirmed")
    check(sum(flags) == info["n_confirmed"])
    flagged = np.array(flags)[g]
    for label, truth in [("mistakes", miss), ("concept", target)]:
        r = info[label]
        if truth is None:
            check(r is None)
            continue
        a = int(truth[flagged].sum())
        check(
            r["tp"] == a and r["fp"] == flagged.sum() - a and r["fn"] == truth.sum() - a,
            "recovery counts",
        )
        close(r["precision"], a / flagged.sum() if flagged.any() else None)
        close(r["recall"], a / truth.sum() if truth.any() else None)
        close(r["coverage"], flagged.mean())
    close(np.bincount(g, minlength=k), info["test_n"])
    close(np.bincount(g[miss], minlength=k), info["test_errors"])
    counter["slice_families"] += 1
    counter["hypotheses"] += k


def selection(ids, pool, budget):
    check(
        len(ids) == len(np.unique(ids)) == budget and np.isin(ids, pool).all(),
        "query overlap, lost budget or row outside pool",
    )


def verify_seed(root, seed, cfg, data, counter, full, bootstrap):
    base, a, _ = load(root / "audit", seed)
    audit, a_raw, logits = load(root / "acquisition", seed, full=full)
    check(seed == base["seed"] == audit["seed"])
    ids = {
        k: a[k + "_ids"]
        for k in ("initial", "tune", "pool", "calibration", "discovery", "confirmation", "test")
    }
    joined = np.concatenate(list(ids.values()))
    check(len(np.unique(joined)) == len(joined), "role leakage")
    check({k: len(v) for k, v in ids.items()} == base["counts"])
    for role in ["initial", "tune", "calibration", "discovery"]:
        check(cfg[role] == len(ids[role]))
    for role in ["initial", "test"]:
        np.testing.assert_array_equal(ids[role], a_raw[role + "_ids"])
    y, g = a["test_y"], a["test_group"]
    z = a["test_logits"]
    x = None
    if data:
        lookup = {v: i for i, v in enumerate(data["ids"])}
        check(set(lookup) == set(joined))
        for part, roles in enumerate(
            [["initial", "tune", "pool"], ["calibration", "discovery", "confirmation"], ["test"]]
        ):
            for role in roles:
                pos = np.array([lookup[i] for i in ids[role]])
                check(np.all(data["split"][pos] == part), "source split violation")
                if role + "_y" in a:
                    np.testing.assert_array_equal(data["y"][pos], a[role + "_y"])
        pos = np.array([lookup[i] for i in ids["test"]])
        np.testing.assert_array_equal(data["groups"][pos], g)
        features = data[cfg.get("features", "resnet")][pos].astype(float)
        norm = np.linalg.norm(features, axis=1, keepdims=True)
        x = features / np.where(norm > 0, norm, 1.0)
        close(x @ a["parameters"][:-1] + a["parameters"][-1], z, "baseline logits")
        if cfg["dataset"] == "waterbirds":
            mix = np.bincount(data["groups"][data["split"] == 0], minlength=4)
            by_group = [np.mean(z[g == j].argmax(1) == y[g == j]) for j in range(4)]
            close(
                np.average(by_group, weights=mix), base["performance"]["train_prevalence_weighted"]
            )
    accuracy(y, g, z.argmax(1), base["performance"])
    probability_scores(z, y, base)
    e = a["confirmation_logits"].argmax(1) != a["confirmation_y"]
    miss = z.argmax(1) != y
    target = {"waterbirds": np.isin(g, [1, 2]), "cifar10": g != 0, "clinc150": None}[cfg["dataset"]]
    check(
        set(base["discovery"]) == {"aware", "gmm", "kmeans", "errors", "random"},
        "candidate methods",
    )
    for method, r in base["discovery"].items():
        check(len(r["confirmation"]) == cfg["slices"]["k"], "incomplete discovery family")
        check_audit(
            a[method + "_test"],
            a[method + "_confirmation"],
            e,
            miss,
            target,
            r,
            cfg["slices"],
            counter,
            seed,
            bootstrap,
        )
    for method in cfg["methods"]:
        selected = a_raw[method + "_ids"]
        selection(selected, ids["pool"], max(cfg["budgets"]))
        check(len(selected) == audit["selection"][method]["n"], "selection count")
        scores = a_raw[method + "_scores"]
        check(
            scores.shape == selected.shape and np.isfinite(scores).all(),
            "invalid acquisition scores",
        )
        for b in cfg["budgets"]:
            counts = audit["selection"][method]["evaluated_group_counts"][str(b)]
            check(sum(counts) == b)
            if data:
                groups = data["groups"][[lookup[i] for i in selected[:b]]]
                np.testing.assert_array_equal(np.bincount(groups, minlength=len(counts)), counts)
            counter["prefixes"] += 1
    np.testing.assert_array_equal(a_raw["initial_0_parameters"], a["parameters"])

    def check_model(name, record, raw, scores):
        pred = raw[name + "_pred"]
        accuracy(y, g, pred, record)
        if full:
            zz = scores[name]
            np.testing.assert_array_equal(zz.argmax(1), pred)
            if x is not None:
                theta = raw[name + "_parameters"]
                close(x @ theta[:-1] + theta[-1], zz, "reconstructed logits")
            if name != "cost":
                probability_scores(zz, y, record)
            counter["logit_arrays"] += 1
        counter["classifier_records"] += 1

    for key, model in audit["models"].items():
        check_model(key, model, a_raw, logits)

    sensitivity = None
    if cfg["dataset"] == "waterbirds":
        sensitivity, raw, logits = load(root / "ablations", seed, full=full)
        check(sensitivity["seed"] == seed)
        np.testing.assert_array_equal(raw["test_ids"], ids["test"])
        b = cfg["primary_budget"]
        for name, record in sensitivity["variants"].items():
            check_model(name, record["model"], raw, logits)
            selection(raw[name + "_ids"], ids["pool"], b)
            check_audit(
                raw[name + "_test"],
                raw[name + "_confirmation"],
                e,
                miss,
                target,
                record,
                cfg["slices"],
                counter,
                seed,
                bootstrap,
            )
            if data:
                assigned = data["groups"][[lookup[i] for i in raw[name + "_ids"]]]
                close(np.bincount(assigned, minlength=4), record["groups_queried"], "ablation mix")
            check(
                np.intersect1d(raw[name + "_ids"], a_raw["failure_ids"][:b]).size
                == record["overlap"]
            )
            counter["prefixes"] += 1
        for variant, policy in [("no_severity", "hybrid"), ("reference", "failure")]:
            np.testing.assert_array_equal(raw[variant + "_ids"], a_raw[policy + "_ids"][:b])
            np.testing.assert_array_equal(raw[variant + "_pred"], a_raw[f"{policy}_{b}_pred"])
        expected = np.concatenate(
            [
                ids["initial"],
                ids["calibration"],
                ids["discovery"],
                ids["confirmation"],
                a_raw["random_ids"][:b],
            ]
        )
        np.testing.assert_array_equal(expected, raw["cost_train_ids"])
        check_model("cost", sensitivity["cost"], raw, logits)
    counter["seeds"] += 1
    return base, audit, sensitivity


def verify_dataset(root: Path, configs: Path, cache: Path | None, full: bool, bootstrap):
    counter = Counter()
    cfg = read(root / "config.json")
    check(cfg == read(configs / (root.name + ".json")), "configuration drift")
    data = {}
    manifest = read(root / "preparation.json")
    if cache:
        for k, spec in manifest["arrays"].items():
            path = cache / root.name / (k + ".npy")
            verify_hash(path, spec["sha256"])
            data[k] = np.load(path, allow_pickle=False, mmap_mode="r")
            check(list(data[k].shape) == spec["shape"] and str(data[k].dtype) == spec["dtype"])
    runs = [verify_seed(root, s, cfg, data, counter, full, bootstrap) for s in cfg["seeds"]]
    audit = read(root / "audit" / "summary.json")["summary"]
    summary = read(root / "acquisition" / "summary.json")
    b = cfg["primary_budget"]
    check(summary["seeds"] == cfg["seeds"], "seed order")
    expected = {"initial_0", f"class_{b}", f"slice_{b}"} | {
        f"{method}_{budget}" for method in cfg["methods"] for budget in cfg["budgets"]
    }
    check(set(summary["aggregate"]) == expected, "incomplete policy summary")
    check(all(set(r["models"]) == expected for _, r, _ in runs), "incomplete per-seed models")
    check(sum(base["head_converged"] for base, _, _ in runs) == audit["converged_heads"])
    check(
        all(model["converged"] for _, r, _ in runs for model in r["models"].values())
        == summary["all_converged"]
    )
    for method, mean in audit["mean_confirmed"].items():
        close(np.mean([base["discovery"][method]["n_confirmed"] for base, _, _ in runs]), mean)
    table = root.parent / "tables" / "summary.json"
    if table.is_file():
        published = read(table)[root.name]
        check(published["seeds"] == cfg["seeds"])
        check(published["counts"] == runs[0][0]["counts"])
        check(set(published["contrasts"]) == set(cfg["methods"]) | {"class", "slice", "initial"})
        for other, row in published["contrasts"].items():
            comparator = "initial_0" if other == "initial" else f"{other}_{b}"
            for key in ("overall", "worst"):
                interval(
                    [
                        r["models"][f"failure_{b}"][key] - r["models"][comparator][key]
                        for _, r, _ in runs
                    ],
                    row[key],
                )
    for key in ["overall", "worst"]:
        close(np.mean([base["performance"][key] for base, _, _ in runs]), audit[key])
        for prefix in summary["aggregate"]:
            interval(
                [r["models"][prefix][key] for _, r, _ in runs], summary["aggregate"][prefix][key]
            )
        deltas = [
            r["models"][f"failure_{b}"][key] - r["models"][f"random_{b}"][key] for _, r, _ in runs
        ]
        interval(deltas, summary["primary"][key])
        close(deltas, summary["primary"][key]["deltas"])
        for m in cfg["methods"]:
            pts = ["initial_0"] + [f"{m}_{n}" for n in cfg["budgets"]]
            widths = np.diff([0, *cfg["budgets"]])
            areas = []
            for _, r, _ in runs:
                v = [r["models"][i][key] for i in pts]
                areas.append(
                    np.average([(a + b) / 2 for a, b in itertools.pairwise(v)], weights=widths)
                )
            interval(areas, summary["area"][m][key])
    primary = summary["primary"]
    check(
        primary["supportive"]
        == (
            primary["overall"]["ci"][0] > -cfg["max_overall_drop"] and primary["worst"]["ci"][0] > 0
        )
    )
    if root.name == "waterbirds":
        analysis = read(root / "sensitivity.json")
        verify_hash(root / "sensitivity.npz", analysis["raw_sha256"])
        with np.load(root / "sensitivity.npz", allow_pickle=False) as draws:
            for key in draws:
                for i, contrast in enumerate(analysis["contrasts"]):
                    for j, metric in enumerate(analysis["metrics"]):
                        close(
                            np.percentile(draws[key][:, i, j], [2.5, 50, 97.5]),
                            analysis[key][contrast][metric],
                        )
        extra = read(root / "ablations" / "summary.json")
        check(len(extra["variants"]) == 19 and extra["seeds"] == cfg["seeds"])
        for name, doc in extra["variants"].items():
            rows = [r["variants"][name] for _, _, r in runs]
            close(np.mean([r["overlap"] for r in rows]), doc["mean_overlap"])
            close(np.mean([r["n_confirmed"] for r in rows]), doc["mean_confirmed"])
            close(
                np.mean([sum(r["groups_queried"][1:3]) for r in rows]), doc["mean_mismatch_count"]
            )
            check(sum(r["diagnostics"]["converged"] for r in rows) == doc["converged_em"])
            check(sum(r["model"]["converged"] for r in rows) == doc["converged_heads"])
        for _, _, r in runs:
            changes = sum(
                first["status"] != second["status"]
                for first, second in zip(
                    r["variants"]["reference"]["confirmation"],
                    r["variants"]["long_em"]["confirmation"],
                    strict=True,
                )
            )
            check(changes == extra["em_status_changes"][str(r["seed"])], "EM cap sensitivity")
        for key in ["overall", "worst"]:
            interval([r["cost"][key] for _, _, r in runs], extra["no_audit"][key])
            interval(
                [r["cost"][key] - r["variants"]["reference"]["model"][key] for _, _, r in runs],
                extra["no_audit_minus_failure"][key],
            )
            for name, doc in extra["variants"].items():
                interval(
                    [r["variants"][name]["model"][key] for _, _, r in runs], doc["performance"][key]
                )
                interval(
                    [
                        r["variants"][name]["model"][key] - r["variants"]["reference"]["model"][key]
                        for _, _, r in runs
                    ],
                    doc["delta"][key],
                )
        adj = step_down(
            [
                row["p_value"]
                for base, _, _ in runs
                for row in base["discovery"]["aware"]["confirmation"]
            ]
        )
        sensitivity = extra["holm_sensitivity"]
        close(adj, [h["global_adjusted_p"] for h in sensitivity["hypotheses"]])
        check(sum(adj <= cfg["slices"]["alpha"]) == sensitivity["surviving"])
    if root.name == "clinc150":
        semantics(root, counter)
    return dict(counter)


def semantics(root: Path, counter: Counter):
    records = read(root / "semantics.json")
    verify_hash(root / "permutations.npz", records["raw_sha256"])
    with np.load(root / "permutations.npz", allow_pickle=False) as null:
        for seed, methods in records["results"].items():
            record, a, _ = load(root / "audit", int(seed))
            for method, stats in methods.items():
                tests = record["discovery"][method]["confirmation"]
                status = np.array([row["status"] == "confirmed" for row in tests], dtype=int)
                for kind, row in stats.items():
                    s = a[method + "_test"]
                    if kind == "flag":
                        s = status[s]
                    total = 0.0
                    for domain in np.unique(a["test_y"]):
                        idx = a["test_y"] == domain
                        pairs = np.zeros((len(tests), 150))
                        np.add.at(pairs, (s[idx], a["test_group"][idx]), 1)
                        expected = np.outer(pairs.sum(1), pairs.sum(0)) / idx.sum()
                        mask = pairs > 0
                        total += np.sum(pairs[mask] * np.log(pairs[mask] / expected[mask]))
                    estimate = total / len(s)
                    draws = null[f"{method}_{kind}_{seed}"]
                    check(len(draws) == row["repeats"])
                    close(estimate, row["observed"])
                    close(draws.mean(), row["null_mean"])
                    close(np.percentile(draws, 95), row["null_q95"])
                    close(estimate - draws.mean(), row["excess"])
                    close(
                        (1 + (draws >= estimate - 1e-12).sum()) / (1 + len(draws)), row["p_value"]
                    )
                    counter["permutation_tests"] += 1


def simulations(folder: Path):
    stats = read(folder / "summary.json")
    with (folder / "trials.csv").open() as f:
        all_rows = list(csv.DictReader(f))
    check(set(stats) == {"null", "alternative"}, "missing simulation arm")
    check(len(all_rows) == sum(row["n"] for row in stats.values()))
    for kind, row in stats.items():
        sample = [r for r in all_rows if r["signal"] == str(kind == "alternative")]
        count = sum(r["any_confirmed"] == "True" for r in sample)
        check(len(sample) == row["n"] and count == row["any_confirmed"])
        check(
            [int(r["seed"]) for r in sample] == list(range(10000, 10000 + len(sample))),
            "simulation seeds",
        )
        close(count / len(sample), row["fraction"], "simulation frequency")
        check(sum(r["unadjusted"] == "True" for r in sample) == row["any_raw_p_below_threshold"])
        close(binomtest(count, len(sample)).proportion_ci(method="wilson"), row["ci"])
        if kind == "alternative":
            for name, key in [("precision", "flagged"), ("recall", "planted_count")]:
                close(
                    sum(int(r["planted_hits"]) for r in sample) / sum(int(r[key]) for r in sample),
                    row["pooled_" + name],
                )
    return len(all_rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--configs", type=Path, default=Path("experiments"))
    cli.add_argument(
        "--cache",
        type=Path,
        help="also check input digests and reconstruct classifier logits from features",
    )
    cli.add_argument(
        "--full", action="store_true", help="require and validate untracked float64 logits"
    )
    cli.add_argument("--output", type=Path)
    cli.add_argument(
        "--save-bootstrap", type=Path, help="write verified resample counts to a new directory"
    )
    args = cli.parse_args()
    stored = args.results / "verification"
    available = (stored / "bootstrap.json").exists() or (stored / "bootstrap.npz").exists()
    bootstrap = BootstrapDraws(stored if available and not args.save_bootstrap else None)
    stats = {"verified": {}, "cache": bool(args.cache), "full": args.full or bool(args.cache)}
    for name in ("waterbirds", "cifar10", "clinc150"):
        stats["verified"][name] = verify_dataset(
            args.results / name, args.configs, args.cache, stats["full"], bootstrap
        )
        print(name, stats["verified"][name], flush=True)
    stats["simulation_trials"] = simulations(args.results / "null")
    check(bootstrap.seen == set(bootstrap.draws), "unused bootstrap contrasts")
    if args.save_bootstrap:
        bootstrap.save(args.save_bootstrap)
    mode = "archived" if bootstrap.replay else "regenerated"
    print(len(bootstrap.draws), mode, "bootstrap contrasts checked")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(stats, indent=2) + "\n")
    print("All requested checks passed.")
