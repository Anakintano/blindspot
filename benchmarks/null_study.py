"""Repeat a full frozen audit under a global null and one planted alternative."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from blindspot.core import Batch, SliceConfig
from blindspot.discovery import Discoverer
from blindspot.statistics import validate, wilson


def trial(seed: int, signal: bool) -> dict[str, int | bool | float]:
    rng = np.random.default_rng(seed)
    n = 500
    group = rng.integers(0, 6, n * 2)
    x = rng.normal(0, 0.12, (2 * n, 6)) + np.eye(6)[group]
    logits = np.column_stack((rng.uniform(0.2, 2.0, 2 * n), np.zeros(n * 2)))
    # Class 0 always predicted. Under the null, errors are iid independent of x and logits.
    labels = (rng.random(2 * n) < np.where((group == 2) & signal, 0.45, 0.12)).astype(int)
    d = Batch([f"d{i}" for i in range(n)], x[:n], logits=logits[:n], labels=labels[:n])
    v = Batch([f"v{i}" for i in range(n)], x[n:], logits=logits[n:], labels=labels[n:])
    cfg = SliceConfig(k=6, dimensions=5, bootstrap=200)
    model = Discoverer(cfg, seed=seed).fit(d)
    membership = model.membership(v.embeddings, v.probabilities)
    g = membership.argmax(1)
    rows = validate(g, v.errors, cfg, seed=seed)
    flag = np.array([r.confirmed for r in rows])[g]
    return dict(
        seed=seed,
        signal=signal,
        any_confirmed=bool(flag.any()),
        unadjusted=bool(any(r.p_value <= cfg.alpha for r in rows)),
        planted_hits=int(np.sum(flag & (group[n:] == 2))),
        flagged=int(flag.sum()),
        planted_count=int((group[n:] == 2).sum()),
    )


def run(out: Path, repeats: int) -> None:
    out.mkdir(exist_ok=True, parents=True)
    records = [trial(10000 + i, s) for s in [False, True] for i in range(repeats)]
    with (out / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary = {}
    for name, s in [("null", False), ("alternative", True)]:
        rows = [r for r in records if r["signal"] == s]
        count = int(sum(r["any_confirmed"] for r in rows))
        entry = {
            "n": len(rows),
            "any_confirmed": count,
            "fraction": count / len(rows),
            "ci": wilson(count, len(rows)),
            "any_raw_p_below_threshold": sum(r["unadjusted"] for r in rows),
        }
        if s:
            hits = sum(r["planted_hits"] for r in rows)
            entry["pooled_recall"] = hits / sum(r["planted_count"] for r in rows)
            entry["pooled_precision"] = hits / sum(r["flagged"] for r in rows)
        summary[name] = entry
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repeats", type=int, default=1000)
    cli.add_argument("--output", type=Path, default=Path("results/null"))
    opts = cli.parse_args()
    run(opts.output, opts.repeats)
