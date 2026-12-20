# Blindspot documentation

Choose a path based on what you have today.

|Start with|Read|Run|
|---|---|---|
|An empty laptop|[Installation](installation.md), [quickstart](quickstart.md)|`blindspot dashboard --demo`|
|A set of saved predictions|[Archive format](formats.md), [command line](cli.md)|`blindspot audit --config config.yaml`|
|A trained model|[Python interfaces](api.md), [examples](../examples/README.md)|`python examples/torch_features.py`|
|Two versions on the same inputs|[Comparison rules](api.md#compare-models), [limitations](limitations.md)|`blindspot compare --reference sensor-original --current sensor-cropped` after `blindspot demo`|
|An annotation budget|[Label and refit](../examples/label_and_refit.py), [selection math](algorithms.md#label-acquisition)|`python examples/label_and_refit.py`|
|A local client|[HTTP API](http.md), [security](../SECURITY.md)|`blindspot dashboard`|
|An experimental finding to check|[Record map](../results/README.md), [benchmarks](benchmarks.md)|`python scripts/verify_results.py`|
|A failure to diagnose|[Troubleshooting](troubleshooting.md), [resource costs](performance.md)|`blindspot runs --json`|

## Understand the research

- Work through the [20-topic learning guide](learning-guide.md) with the [notebooks](../examples/README.md). The [algorithm reference](algorithms.md) formalizes each estimator, assumption and computational cost.
- Read the [literature matrix](../research/literature.md), [comparison with adjacent tools](../research/comparison.md), [primary protocol](../research/protocol.md), [intervention design](../research/interventions.md) and [secondary protocols](../research/secondary.md).
- Inspect the [study PDF](../research/report.md), [Markdown version](../research/report.md), [figures](../results/figures) or [tables](../results/tables). The [portfolio](../portfolio/README.md) includes presentation materials and study prompts.

## Understand the system

The [architecture](architecture.md) separates the numerical package, local run store and display. The [design contract](interface-contract.md) describes dashboard states. See [contributing](../CONTRIBUTING.md), [release procedure](release.md), [final audit](final-audit.md), current state, [limitations](limitations.md) and [roadmap](../ROADMAP.md). Commands in these pages assume a full source checkout and an activated Python environment unless specified otherwise.
