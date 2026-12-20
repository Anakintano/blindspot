"""Generate publication charts from measured artifacts and persist their input map."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from benchmarks.common import file_digest, save_json
from scripts.tables import read, summarise

INK = "#18303A"
SLATE = "#546475"
TEAL = "#006E64"
BLUE = "#2D5BAD"
ORANGE = "#BD4828"
OCHRE = "#A56A13"
PURPLE = "#754F90"
GRID = "#DDE4E5"
PALE = "#EEF4F3"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 13,
        "axes.labelcolor": SLATE,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 7,
        "ytick.major.pad": 7,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "figure.constrained_layout.h_pad": 0.085,
        "figure.constrained_layout.w_pad": 0.1,
    }
)


def dots(names, colors):
    return [
        Line2D([], [], marker="o", linestyle="none", ms=7, color=c, label=n)
        for n, c in zip(names, colors, strict=True)
    ]


def style(ax, title, grid="y", percent="y"):
    ax.set_title(title, loc="left", color=INK)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    if percent in ("x", "y"):
        getattr(ax, percent + "axis").set_major_formatter(PercentFormatter(1, decimals=0))


class Figures:
    def __init__(self, root, output):
        self.root = root
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.primary = root / "waterbirds"
        self.table = read(root / "tables" / "summary.json")
        self.w = self.table["waterbirds"]
        self.seeds = self.w["seeds"]
        self.audits = [read(self.primary / "audit" / f"seed-{s}.json") for s in self.seeds]
        self.runs = [read(self.primary / "acquisition" / f"seed-{s}.json") for s in self.seeds]
        self.ablation = read(self.primary / "ablations" / "summary.json")
        self.paths = {}

    def save(self, fig, key, caption, *sources):
        path = self.output / (key + ".png")
        fig.savefig(
            path, dpi=175, facecolor="white", metadata={"Software": "Blindspot • scripts.figures"}
        )
        plt.close(fig)
        self.paths[key] = {
            "file": path.name,
            "sha256": file_digest(path),
            "caption": caption,
            "source": list(sources),
        }

    def curves(self):
        lines = [
            ("random", "Random", SLATE, "s", "--"),
            ("diversity", "Diversity", OCHRE, "x", ":"),
            ("coreset", "Core-set", PURPLE, "^", "-."),
            ("badge", "BADGE", "#497D90", "P", "--"),
            ("hybrid", "Hybrid", BLUE, "D", ":"),
            ("entropy", "Entropy = margin", ORANGE, "^", "--"),
            ("failure", "Failure-aware", TEAL, "o", "-"),
        ]
        for metric, heading, bounds in [
            ("worst", "Worst-group accuracy", (0.24, 0.51)),
            ("overall", "Overall accuracy", (0.80, 0.84)),
        ]:
            fig, ax = plt.subplots(figsize=(10, 4.05), layout="constrained")
            style(ax, heading + " across ten paired Waterbirds runs")
            x = [0, 32, 128, 512]
            for method, name, color, mark, line in lines:
                scores = [
                    self.w["strategies"][f"{method}_{n}" if n else "initial_0"][metric]["mean"]
                    for n in x
                ]
                ax.plot(
                    x,
                    scores,
                    label=name,
                    lw=2.45 if method == "failure" else 1.65,
                    color=color,
                    ls=line,
                    marker=mark,
                    markersize=6.5,
                    mec=color,
                    mfc=color if method == "failure" else "white",
                    mew=1.25,
                )
            ax.set(xticks=x, xlim=(-9, 525), ylim=bounds, xlabel="Additional labels per policy")
            if metric == "overall":
                ax.set_yticks(np.arange(0.8, 0.841, 0.01))
            ax.legend(
                loc="center left", bbox_to_anchor=(1.008, 0.5), handlelength=3, labelspacing=1
            )
            self.save(
                fig,
                metric + "-budget",
                heading
                + " on the fixed test set. Each line joins the mean at four budgets. Binary margin and entropy selected the same examples.",
                "waterbirds/acquisition/seed-*.json",
            )

    def discovery(self):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", sharey=True)
        methods = ["aware", "gmm", "kmeans", "errors", "random"]
        for ax, target, title in zip(
            axes,
            ["mistakes", "concept"],
            ["Model mistakes", "Bird / background mismatch"],
            strict=True,
        ):
            style(ax, title, grid="x", percent="x")
            ax.set(xticks=np.arange(0, 1.1, 0.25), xlim=(-0.03, 1.04), ylim=(-0.6, 4.6))
            for j, method in enumerate(methods):
                r = self.w["discovery"][method][target]
                for offset, key, color in [(0.13, "precision", TEAL), (-0.13, "recall", ORANGE)]:
                    val = r[key]
                    if val is None:
                        ax.text(
                            0.025, 4 - j + offset, "Undefined", va="center", fontsize=9, color=SLATE
                        )
                    else:
                        ax.hlines(4 - j + offset, 0, val, color=color, lw=2, alpha=0.45)
                        ax.plot(val, 4 - j + offset, "o", color=color, ms=6)
                        ax.text(
                            val + 0.032,
                            4 - j + offset,
                            f"{val:.1%}",
                            va="center",
                            fontsize=9,
                            color=color,
                        )
        axes[0].set_yticks(
            np.arange(4, -1, -1), ["Aware GMM", "GMM", "K-means", "Errors only", "Random"]
        )
        fig.legend(
            handles=dots(["Precision", "Recall"], [TEAL, ORANGE]),
            loc="outside lower center",
            ncols=2,
        )
        self.save(
            fig,
            "recovery",
            "Pooled test counts for the union of confirmed slices over ten runs. Random groups never confirmed, so precision is undefined.",
            "waterbirds/audit/seed-*.json",
        )

    def calibration(self):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(10, 3.8), layout="constrained", width_ratios=[1, 1]
        )
        style(left, "Reliability on unseen images")
        style(right, "Predicted confidence")
        left.plot([0.48, 1], [0.48, 1], linestyle="--", lw=1.5, color=SLATE)
        for key, color, direction in [("before", SLATE, -1), ("after", TEAL, 1)]:
            counts = []
            acc = []
            conf = []
            for b in range(5, 10):
                records = [a["reliability_" + key][b] for a in self.audits]
                weights = [r["n"] for r in records]
                counts.append(sum(weights))
                acc.append(np.average([r["accuracy"] or 0 for r in records], weights=weights))
                conf.append(np.average([r["confidence"] or 0 for r in records], weights=weights))
            left.plot(
                conf,
                acc,
                marker="o",
                ms=6,
                lw=2,
                color=color,
                linestyle="--" if key == "before" else "-",
            )
            right.bar(
                np.arange(5) + 0.19 * direction,
                np.array(counts) / sum(counts),
                width=0.36,
                color=color,
            )
        left.set(
            xlabel="Mean confidence",
            ylabel="Fraction correct",
            xlim=(0.48, 1.015),
            ylim=(0.48, 1.015),
        )
        left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        right.set(
            xticks=np.arange(5),
            xticklabels=["50–60", "60–70", "70–80", "80–90", "90–100"],
            xlabel="Confidence bin (%)",
            ylabel="Share of predictions",
        )
        fig.legend(
            handles=dots(["Unscaled", "Temperature-scaled"], [SLATE, TEAL]),
            loc="outside lower center",
            ncols=2,
        )
        self.save(
            fig,
            "calibration",
            "Calibration of initial Waterbirds classifiers. Each held-out image appears once per seed. Points pool nonempty bins. Mean ECE is computed separately per seed.",
            "waterbirds/audit/seed-*.json",
        )

    def groups(self):
        fig, ax = plt.subplots(figsize=(10, 3.65), layout="constrained")
        style(ax, "Waterbirds per-group accuracy at 128 additional labels", "x", "x")
        labels = [
            "Landbird on land",
            "Landbird on water",
            "Waterbird on land",
            "Waterbird on water",
        ]
        score = self.w["strategies"]
        for k in range(4):
            j = 3 - k
            pair = [score[m]["groups"][str(k)] for m in ["initial_0", "failure_128"]]
            x, y = (p["mean"] for p in pair)
            ax.plot([x, y], [j, j], color=GRID, lw=3)
            for r, col, mark in zip(pair, [SLATE, TEAL], ["s", "o"], strict=True):
                ax.errorbar(
                    r["mean"], j, xerr=r["sd"], fmt=mark, color=col, ms=6, capsize=3, elinewidth=1.4
                )
            ax.text(
                1.08,
                j,
                f"{x:.1%}   →   {y:.1%}",
                color=TEAL if y >= x else ORANGE,
                va="center",
                fontsize=10,
            )
            labels[k] += f"   ({pair[0]['test_n']:,})"
        ax.set(
            yticks=range(3, -1, -1),
            yticklabels=labels,
            xticks=np.arange(0, 1.01, 0.2),
            xlim=(-0.01, 1.38),
            ylim=(-0.5, 3.5),
        )
        ax.legend(
            handles=[
                Line2D([], [], marker=mark, color=c, ls="none", label=name)
                for mark, c, name in [
                    ("s", SLATE, "Original"),
                    ("o", TEAL, "Refit on failure-aware queries"),
                ]
            ],
            loc="upper center",
            bbox_to_anchor=(0.46, -0.11),
            ncols=2,
        )
        self.save(
            fig,
            "groups",
            "Means and one sample SD over ten seeds. Parentheses count distinct test images. Group definitions are withheld from the policies.",
            "waterbirds/acquisition/seed-*.json",
        )

    def comparison(self):
        methods = [
            "initial_0",
            "random_128",
            "entropy_128",
            "failure_128",
            "slice_128",
            "class_128",
            "direct",
        ]
        names = [
            "Initial head",
            "Random",
            "Entropy",
            "Failure-aware",
            " + slice weights",
            " + class weights",
            "Audit rows for training*",
        ]
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.15), layout="constrained", sharey=True)
        for ax, key, title in zip(
            axes, ["worst", "overall"], ["Minimum group", "Overall"], strict=True
        ):
            style(ax, title, "x", "x")
            ref = self.w["strategies"]["initial_0"][key]["mean"]
            ax.axvline(ref, c=SLATE, ls=":", lw=1.5)
            for i, method in enumerate(methods):
                stats = (
                    self.ablation["no_audit"][key]
                    if method == "direct"
                    else self.w["strategies"][method][key]
                )
                mean = stats["mean"]
                col = [SLATE, SLATE, BLUE, TEAL, TEAL, ORANGE, PURPLE][i]
                ax.errorbar(
                    mean,
                    6 - i,
                    xerr=mean - stats["ci"][0],
                    fmt="o" if i != 6 else "D",
                    ms=6,
                    lw=1.7,
                    capsize=3,
                    color=col,
                )
                ax.text(
                    0.98,
                    6 - i,
                    f"{mean:.1%}",
                    color=col,
                    va="center",
                    ha="right",
                    transform=ax.get_yaxis_transform(),
                )
            ax.axhline(0.5, color=GRID, ls="--")
            ax.set_ylim(-0.55, 6.55)
        axes[0].set(
            yticks=np.arange(6, -1, -1),
            yticklabels=names,
            xlim=(0.18, 0.738),
            xticks=[0.2, 0.3, 0.4, 0.5, 0.6],
        )
        axes[1].set(xlim=(0.742, 0.978), xticks=[0.75, 0.8, 0.85, 0.9])
        self.save(
            fig,
            "comparison",
            "Ten-seed means and marginal 95% Student intervals. All queries use 128 labels. Weighted heads reuse failure-aware queries. The starred arm instead trains on all audit rows and 128 random labels.",
            "waterbirds/acquisition/seed-*.json",
            "waterbirds/ablations/summary.json",
        )

    def projection(self):
        fig, axes = plt.subplots(
            1, 2, figsize=(10, 4.0), layout="constrained", sharex=True, sharey=True
        )
        s = self.seeds[0]
        with np.load(self.primary / "audit" / f"seed-{s}.npz", allow_pickle=False) as raw:
            x, y = raw["projection"].T
            known = np.isin(raw["test_group"], [1, 2])
            flag = np.array(
                [
                    r["status"] == "confirmed"
                    for r in self.audits[0]["discovery"]["aware"]["confirmation"]
                ]
            )[raw["aware_test"]]
        for ax, mask, col, title in zip(
            axes,
            [flag, known],
            [TEAL, ORANGE],
            ["Confirmed slice membership", "Recorded mismatch"],
            strict=True,
        ):
            style(ax, title, grid=None, percent=None)
            ax.scatter(x[~mask], y[~mask], s=6, c="#C5CED6", alpha=0.53, edgecolors="none")
            ax.scatter(x[mask], y[mask], s=6, c=col, alpha=0.5, edgecolors="none")
            ax.set_xlabel("Principal component 1")
            ax.text(
                0.03,
                0.95,
                f"{mask.sum():,} of {len(mask):,} highlighted",
                transform=ax.transAxes,
                va="top",
                color=col,
                fontsize=10,
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none"},
            )
        axes[0].set_ylabel("Principal component 2")
        self.save(
            fig,
            "projection",
            "Seed 11. Same test points and axes in both plots. Discovery-fitted PCA of normalized ResNet activations omits other dimensions. Apparent overlap in 2D is not a recovery metric.",
            "waterbirds/audit/seed-11.npz",
            "waterbirds/audit/seed-11.json",
        )

    def seeds_plot(self):
        fig, ax = plt.subplots(figsize=(10, 3.7), layout="constrained")
        style(ax, "Worst-group change at 128 labels by Waterbirds seed", percent=None)
        ax.axhline(0, c=SLATE, lw=1.3)
        for method, offset, col, mark in [
            ("random", -0.12, TEAL, "o"),
            ("entropy", 0.12, ORANGE, "s"),
        ]:
            vals = [
                100 * (v["models"]["failure_128"]["worst"] - v["models"][f"{method}_128"]["worst"])
                for v in self.runs
            ]
            pts = np.arange(len(vals)) + offset
            ax.vlines(pts, 0, vals, lw=2, color=col, alpha=0.65)
            ax.scatter(
                pts, vals, marker=mark, color=col, s=32, label="Failure-aware minus " + method
            )
        ax.set(
            xticks=np.arange(len(self.seeds)),
            xticklabels=self.seeds,
            ylabel="Percentage points",
            xlabel="Randomization seed",
        )
        fig.legend(loc="outside lower center", ncols=2)
        self.save(
            fig,
            "seeds",
            "Matched differences for each of ten randomizations, using one common test set. Scores above zero favor failure-aware acquisition.",
            "waterbirds/acquisition/seed-*.json",
        )

    def ablations(self):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.4), layout="constrained", sharey=True)
        items = [
            ("clip", "OpenCLIP features"),
            ("logits", "Head logits"),
            ("k4", "4 components"),
            ("k16", "16 components"),
            ("d6", "6 principal axes"),
            ("d24", "24 principal axes"),
            ("floor_low", "Variance floor 0.0001"),
            ("floor_high", "Variance floor 0.01"),
            ("no_errors", "No error channel"),
            ("no_entropy_feature", "No entropy feature"),
            ("long_em", "500 EM steps"),
            ("no_uncertainty", "No query entropy"),
            ("no_severity", "No severity (hybrid)"),
            ("no_diversity", "No diversity"),
            ("no_coverage", "No coverage"),
            ("undiscounted", "Raw severity"),
            ("lower_bound", "Lower severity limit"),
            ("adaptive", "Adaptive weight"),
        ]
        for ax, key, title in zip(
            axes,
            ["worst", "overall"],
            ["Worst-group change (pp)", "Overall change (pp)"],
            strict=True,
        ):
            style(ax, title, "x", None)
            ax.axvline(0, c=SLATE, ls="--", lw=1.25)
            for i, (name, _) in enumerate(items):
                row = self.ablation["variants"][name]["delta"][key]
                mu = 100 * row["mean"]
                lo, hi = 100 * np.array(row["ci"])
                c = ORANGE if hi < 0 else TEAL if lo > 0 else SLATE
                ax.errorbar(mu, 17 - i, xerr=mu - lo, color=c, capsize=2.4, ms=5, fmt="o", lw=1.4)
            ax.axhline(6.5, color=GRID, lw=1.5)
            ax.set_ylim(-0.6, 17.6)
        axes[0].set_yticks(np.arange(17, -1, -1), [n for _, n in items], fontsize=10)
        self.save(
            fig,
            "ablations",
            "One factor at a time minus the registered 128-label policy. Means and unadjusted paired 95% Student intervals in percentage points. These exploratory contrasts are correlated.",
            "waterbirds/ablations/summary.json",
        )

    def performance(self):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharey=True)
        profile = read(self.root / "profile" / "kernels.json")
        data = profile["kernels"]
        measurements = np.array([row["median_seconds"] for row in data.values()]) * 1000
        cpu = profile["environment"]["cpu"] or profile["environment"]["arch"]
        repeats = len(data["fit_five"]["seconds"][0])
        for ax, title, key, unit in zip(
            axes,
            ["Median time (ms, log scale)", "Peak traced allocation (MiB)"],
            ["median_seconds", "traced_peak_mib"],
            [1000, 1],
            strict=True,
        ):
            style(ax, title, "x", None)
            if key == "median_seconds":
                ax.set_xscale("log")
                if measurements.min() >= 0.3 and measurements.max() <= 580:
                    ax.set_xlim(0.25, 650)
                    ax.set_xticks(
                        [0.5, 1, 5, 10, 50, 100, 500], ["0.5", "1", "5", "10", "50", "100", "500"]
                    )
                else:
                    ax.margins(x=0.08)
                ax.minorticks_off()
            for j, k in enumerate(["load_initial", "normalization", "fit_five", "rank_eight"]):
                a, b = np.array(data[k][key]) * unit
                ax.plot([a, b], [3 - j, 3 - j], lw=2, color="#BFCBCC")
                ax.plot(
                    a,
                    3 - j,
                    "s",
                    ms=7,
                    markerfacecolor="white",
                    markeredgecolor=SLATE,
                    markeredgewidth=1.6,
                )
                ax.plot(b, 3 - j, "o", ms=6, color=TEAL)
            ax.set_ylim(-0.55, 3.55)
        axes[0].set_yticks(
            range(3, -1, -1),
            ["Load 600 rows", "Normalize all rows", "Fit five methods", "Rank eight queues"],
        )
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="s",
                    ls="none",
                    ms=7,
                    color=SLATE,
                    mfc="white",
                    label="Independent / eager",
                ),
                *dots(["Shared / blocked"], [TEAL]),
            ],
            ncols=2,
            loc="outside lower center",
        )
        self.save(
            fig,
            "resources",
            f"Waterbirds seed {profile['seed']} on {cpu}. {repeats} timing repetitions, separate traced peaks. Traced allocations exclude untracked native and device memory.",
            "profile/kernels.json",
        )

    def secondary(self):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), layout="constrained", sharey=True)
        methods = [
            "random",
            "failure",
            "entropy",
            "margin",
            "badge",
            "hybrid",
            "coreset",
            "diversity",
        ]
        for ax, ds, title in zip(
            axes,
            ["cifar10", "clinc150"],
            ["Worst CIFAR-10 condition", "Worst CLINC150 intent"],
            strict=True,
        ):
            style(ax, title, "x", "x")
            for j, m in enumerate(methods):
                row = self.table[ds]["strategies"][m + "_128"]["worst"]
                ax.errorbar(
                    row["mean"],
                    7 - j,
                    xerr=row["sd"],
                    fmt="o",
                    ms=6,
                    color=TEAL if m == "failure" else SLATE,
                    capsize=2.5,
                    lw=1.55,
                )
            ax.set_xlim(0, 0.36)
            ax.set_xticks([0, 0.1, 0.2, 0.3])
            ax.set_ylim(-0.6, 7.6)
        axes[0].set_yticks(
            range(7, -1, -1),
            [
                "Random",
                "Failure-aware",
                "Entropy",
                "Margin",
                "BADGE",
                "Hybrid",
                "Core-set",
                "Diversity",
            ],
        )
        self.save(
            fig,
            "secondary",
            "Mean ± one run SD at 128 labels over five seeds. Tasks and group counts differ. Minima over 150 intents are particularly noisy.",
            "cifar10/acquisition/seed-*.json",
            "clinc150/acquisition/seed-*.json",
        )

    def run(self):
        self.curves()
        self.discovery()
        self.calibration()
        self.groups()
        self.comparison()
        self.projection()
        self.seeds_plot()
        self.ablations()
        self.performance()
        self.secondary()
        save_json(self.output / "index.json", self.paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    summarise(args.results, args.results / "tables")
    Figures(args.results, args.results / "figures").run()
