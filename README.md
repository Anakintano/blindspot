# Blindspot

**Find where your models fail. Understand why. Improve what matters.**

A local Python toolkit for single-label image and text classification. Give it embeddings and model outputs, or extract them from a trusted live model. Blindspot discovers groups of similar mistakes, checks whether they recur on independent examples and ranks new inputs for labeling. The descriptions suggest associations to investigate. Causal explanations require a different experiment.

[Quickstart](docs/quickstart.md) · [Python API](docs/api.md) · [CLI](docs/cli.md) · [Study report](research/report.md) · [Learning guide](docs/learning-guide.md) · [Limitations](docs/limitations.md)



## Try it locally

From the full source directory, use Python 3.11 or newer. The reference environment uses Python 3.12. An ordinary CPU is sufficient for the demonstration. The installed app includes its UI.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[app]"
blindspot dashboard --demo
```

Open [127.0.0.1:8765](http://127.0.0.1:8765) and select **Axis detector**. Both synthetic sensor runs are computed locally. Inspect the backlit slice, select examples, generate a labeling queue and compare against **Center crop**. Stop the server with Ctrl+C. For a terminal-only workflow, install `.` and run these commands in a fresh directory.

```sh
blindspot init sensor
blindspot audit --config sensor/config.yaml
blindspot recommend --run-id demo --budget 16 --output sensor/queue.csv
blindspot report --run-id demo --output sensor/audit.html
```

This creates a numeric archive, a YAML configuration and a private run store under `.blindspot`. The HTML report opens offline. Keep inputs, exports and the run store private. JSON exports can contain original text and thumbnail data. [Install a local wheel or configure optional extras](docs/installation.md).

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

## What the experiment found


The [protocol](research/protocol.md) fixed a primary comparison before evaluation. On Waterbirds, each run started from a frozen ResNet-18 representation, 600 training labels and 1,199 separate audit labels. Eight methods chose equal-size batches from the same 3,795 candidates. The main outcome was the minimum accuracy across four recorded bird type × background groups, hidden during selection.

|128 extra labels · ten seeds|Overall test accuracy|Worst recorded group|
|---|---:|---:|
|Uniform random|81.52%|27.01%|
|Entropy|82.49%|39.10%|
|Uncertainty with diversity and coverage|83.05%|38.52%|
|Failure-aware|82.66%|39.64%|

Failure-aware selection beat random by **12.63 percentage points** on the minimum (paired 95% Student interval +9.57 to +15.69). The difference from entropy was **+0.55 points** (−2.28 to +3.37). These intervals describe split and selection randomness on this fixed corpus. There is no clear evidence that the extra failure term was necessary. At 512 queries entropy had a higher mean minimum. In a separate cost check, using the audit examples for training plus 128 random queries reached 57.91% minimum accuracy and sacrificed the independent audit. That arm also changed the training distribution.

![Waterbirds worst recorded group accuracy over labeling budgets](results/figures/worst-budget.png)

The controlled CIFAR-10 subset and a CLINC150 domain classification study had different outcomes. See the [full analysis](research/report.md), [aggregate tables](results/README.md) and [reproduction instructions](docs/benchmarks.md). The reproduction guide explains how to regenerate and verify individual study records locally.

## How it works

1. **Separate roles.** Temperature fit, discovery, confirmation, selection and final evaluation use distinct examples.
2. **Find candidates.** Normalize embeddings, project with PCA and fit a diagonal Gaussian mixture by EM. An optional powered error term affects fitting. Unseen inputs receive memberships without ground-truth labels.
3. **Confirm.** Test every supported component against its disjoint complement. Report all candidates, Wilson intervals, bootstrap contrasts and Holm-adjusted one-sided Fisher tests.
4. **Act and measure.** Compare acquisition policies, collect selected labels and refit a regularized linear classifier. Check average accuracy, group minima and regressions on untouched inputs.

The [algorithm notes](docs/algorithms.md) explain assumptions and complexity. The [architecture diagrams](docs/architecture.md) trace data flow. The [study](research/report.md) distinguishes established methods from experimental choices. The app is single-user, local and bounded in memory. It provides no fairness certification or general guarantee of improvement.

## Where to go next

- [Documentation index](docs/README.md) and [troubleshooting](docs/troubleshooting.md)
- [Research literature](research/literature.md), [tool comparison](research/comparison.md) and [performance measurements](docs/performance.md)
- [Contributing](CONTRIBUTING.md), [security and privacy](SECURITY.md), [roadmap](ROADMAP.md) and [release checklist](docs/release.md)
- Project status, [verification notes](docs/final-audit.md) and [portfolio materials](portfolio/README.md)

Version 0.1.0 is a local release candidate. The package is called `blindspot-audit` and imports as `blindspot`. No public package or hosted service is required. Original software is under the [MIT license](LICENSE). [Third-party notices](THIRD_PARTY.md) cover bundled dependencies and the separate terms for research data and model weights.
