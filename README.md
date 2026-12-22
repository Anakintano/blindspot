# Blindspot

**Find where your classifier fails and decide what to label next.**

**Project website · [blindspot.amoghastagi.dev ↗](https://blindspot.amoghastagi.dev/)**

Blindspot is a local, MIT-licensed toolkit for single-label image and text classification. It finds groups of similar mistakes, checks whether the pattern holds on separate data, and ranks unlabeled examples for review. Bring embeddings and model outputs, or try the built-in synthetic demo.

[Interactive architecture diagram](https://blindspot.amoghastagi.dev/#architecture) · [Run the demo](#run-the-demo) · [See the benchmark](#waterbirds-benchmark) · [Use your predictions](#use-your-predictions) · [Read the study](research/report.md)

**[Play the narrated walkthrough (0:58)](https://blindspot.amoghastagi.dev/#demo)** · [Silent preview](assets/demo/blindspot-demo.gif)

[![Blindspot demo preview showing the audit dashboard and the cursor pointing at overall accuracy](assets/demo/blindspot-walkthrough.png)](https://blindspot.amoghastagi.dev/#demo)

In the demo, a stripe classifier scores **92.25% overall accuracy**, with **62 mistakes in a 137-frame slice associated with backlighting**. Open that group, inspect one of its mistakes, and export the next 16 examples to label.

## Run the demo

Use Python 3.11 or newer. After installation, the demo runs on a CPU with synthetic data generated locally. The dashboard is bundled with the Python package.

```sh
git clone https://github.com/amohash/blindspot.git
cd blindspot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[app]"
blindspot dashboard --demo --home .blindspot-demo
```

Open [127.0.0.1:8765](http://127.0.0.1:8765) in your browser.

1. Select **Axis detector**. In **Failure slices**, filter to **Confirmed** and open the backlit group.
2. Open a representative sample to compare its label with its prediction.
3. In **Active learning**, enter a budget of **16**, generate the queue, and select **Export CSV**.

Stop the app with Ctrl+C. See the [step-by-step guide](docs/quickstart.md) for the model comparison and terminal-only workflow, or the [installation guide](docs/installation.md) for setup on other platforms.

## Waterbirds benchmark

The [protocol](research/protocol.md) fixed a primary comparison before evaluation. On Waterbirds, each run started from a frozen ResNet-18 representation, 600 training labels and 1,199 separate audit labels. Eight methods chose equal-size batches from the same 3,795 candidates. The main outcome was the minimum accuracy across four recorded bird type × background groups, hidden during selection.

|128 extra labels · ten seeds|Overall test accuracy|Worst recorded group|
|---|---:|---:|
|Uniform random|81.52%|27.01%|
|Entropy|82.49%|39.10%|
|Uncertainty with diversity and coverage|83.05%|38.52%|
|Failure-aware|82.66%|39.64%|

Failure-aware selection beat random by **12.63 percentage points** on the minimum (paired 95% Student interval +9.57 to +15.69). The difference from entropy was **+0.55 points** (−2.28 to +3.37). These intervals describe split and selection randomness on this fixed corpus. There is no clear evidence that the extra failure term was necessary. At 512 queries entropy had a higher mean minimum. In a separate cost check, using the audit examples for training plus 128 random queries reached 57.91% minimum accuracy and sacrificed the independent audit. That arm also changed the training distribution.

![Waterbirds worst recorded group accuracy over labeling budgets](results/figures/worst-budget.png)

The controlled CIFAR-10 subset and CLINC150 domain classification experiments had different outcomes. See the [full analysis](research/report.md), [aggregate tables](results/README.md) and [reproduction instructions](docs/benchmarks.md). The reproduction guide explains how to regenerate and verify individual study records locally.

## Use your predictions

```python
from blindspot import Auditor, SliceConfig
from blindspot.demo import demo_batches

data = demo_batches()  # Replace these with distinct Batch objects for your model.
audit = Auditor.from_partitions(
    data["discovery"], data["confirmation"], calibration=data["calibration"],
    config=SliceConfig(k=5), seed=17,
).run()
for group in audit.evidence:
    print(group.group, group.status, group.errors, group.n)
queue = audit.recommend_samples(data["pool"], budget=16, anchors=data["anchors"])
audit.export_report("audit.html")
```

Use `Auditor.from_arrays` for automatic splitting of independent observations. For multiple visits, adjacent frames or related images, assign entire subjects or sequences to individual roles before importing. Keep a final test set separate. See [file formats](docs/formats.md), [PyTorch features](examples/torch_features.py), [text callbacks](examples/text.py), [label and refit](examples/label_and_refit.py) and [an executed notebook](examples/README.md).

## How it works

1. **Separate roles.** Temperature fit, discovery, confirmation, selection and final evaluation use distinct examples.
2. **Find candidates.** Normalize embeddings, project with PCA and fit a diagonal Gaussian mixture by EM. An optional powered error term affects fitting. Unseen inputs receive memberships without ground-truth labels.
3. **Confirm.** Test every supported component against its disjoint complement. Report all candidates, Wilson intervals, bootstrap contrasts and Holm-adjusted one-sided Fisher tests.
4. **Act and measure.** Compare acquisition policies, collect selected labels and refit a regularized linear classifier. Check average accuracy, group minima and regressions on untouched inputs.

The [algorithm notes](docs/algorithms.md) explain assumptions and complexity. The [architecture diagrams](docs/architecture.md) trace data flow. The [study](research/report.md) distinguishes established methods from experimental choices. The app is single-user, local and bounded in memory. It provides no fairness certification or general guarantee of improvement.

## Where to go next

- [Documentation index](docs/README.md) and [troubleshooting](docs/troubleshooting.md)
- [Research literature](research/literature.md), [tool comparison](research/comparison.md) and [performance measurements](docs/performance.md)
- [Contributing](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md), [security and privacy](SECURITY.md), [roadmap](ROADMAP.md) and [release checklist](docs/release.md)
- Project status, [verification notes](docs/final-audit.md) and [portfolio materials](portfolio/README.md)

Version 0.1.0 is published on GitHub from source as `blindspot-audit` and imports as `blindspot`. No PyPI package or hosted service is required. Original software is under the [MIT license](LICENSE). [Third-party notices](THIRD_PARTY.md) cover bundled dependencies and the separate terms for research data and model weights.
