"""Build a single, offline interactive comparison from compact test predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from scripts.verify_results import check, close, load, read

TEMPLATE = Path(__file__).with_name("explorer.html")
STUDIES = ("waterbirds", "cifar10", "clinc150")
POLICIES = ("failure", "entropy", "margin", "hybrid", "badge", "coreset", "diversity", "random")


def observations(root: Path) -> dict:
    """Return paired seed-level rates, in percent. No input previews or record IDs."""
    studies = {}
    for key in STUDIES:
        path = root / key
        cfg = read(path / "config.json")
        check(cfg["dataset"] == key and cfg["budgets"] == [32, 128, 512])
        check(sorted(cfg["methods"]) == sorted(POLICIES))
        seeds = cfg["seeds"]
        check(all(type(seed) is int for seed in seeds) and len(seeds) == len(set(seeds)) > 1)
        audit, first, _ = load(path / "audit", seeds[0])
        counts = audit["counts"]
        check(all(type(n) is int and n >= 0 for n in counts.values()))
        data = {
            "seeds": seeds,
            "initial": counts["initial"],
            "audit": sum(counts[k] for k in ("calibration", "discovery", "confirmation")),
            "test": counts["test"],
            "critical": round(float(t.isf(0.025, len(seeds) - 1)), 10),
            "rates": {f"{method}_{b}": [] for method in POLICIES for b in cfg["budgets"]},
        }
        for seed in seeds:
            audit, base, _ = load(path / "audit", seed)
            fits, models, _ = load(path / "acquisition", seed)
            check(audit["counts"] == counts, "different numbers of labels or test rows")
            for field in ("test_ids", "test_y", "test_group"):
                np.testing.assert_array_equal(first[field], base[field])
            np.testing.assert_array_equal(base["test_ids"], models["test_ids"])
            y, groups = base["test_y"], base["test_group"].astype(int)
            n = np.bincount(groups)
            check((n > 0).all() and len(y) == counts["test"])
            check(len(n) == {"waterbirds": 4, "cifar10": 5, "clinc150": 150}[key])
            for name, values in data["rates"].items():
                check(models[name + "_pred"].shape == y.shape)
                matches = models[name + "_pred"] == y
                minimum = (np.bincount(groups, weights=matches) / n).min()
                close(minimum, fits["models"][name]["worst"], "minimum accuracy")
                close(matches.mean(), fits["models"][name]["overall"], "overall accuracy")
                values.append([float(minimum * 100), float(matches.mean() * 100)])
        studies[key] = data
    return studies


def render(root: Path, *, embedded: bool = False) -> str:
    encoded = json.dumps(observations(root), allow_nan=False, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf-8")
    if embedded:
        before, header = template.split("<header>")
        template = (
            before.replace('<body class="standalone">', "<body>") + header.split("</header>")[1]
        )
    return template.replace("DATA_GOES_HERE", encoded.replace("<", r"\u003c"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path("results"))
    args = cli.parse_args()
    output = args.results / "explorer.html"
    output.write_text(render(args.results), encoding="utf-8")
    print(f"Saved {output}")
