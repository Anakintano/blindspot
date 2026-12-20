# Executable examples

Run scripts from the full repository root after [installation](../docs/installation.md). The generated examples use local numerical models and data. They require no network access after the relevant Python packages are installed.

|Program|What to check|
|---|---|
|`python examples/quickstart.py`|A round trip through NPZ, both report formats, a 16-row queue and two model versions under `.local/quickstart`|
|`python examples/text.py`|A limited keyword classifier misses a synonym. Inspect the original generated text using a generic prediction callback|
|`python examples/torch_features.py`|With the `torch` extra, a small CPU network's extracted hidden states and logits exactly match direct calls with the same batch shapes|
|`python examples/label_and_refit.py`|One simulated oracle, 24 queried labels and a disjoint 600-row test set|
|`python -m examples.waterbirds --all --check`|After [preparation](../docs/benchmarks.md), compare ten SDK replays with the saved ID orders, head parameters and predictions. Use the original numerical environment for strict matching|

Use the `notebooks` extra to run the sensor notebook. It uses this interpreter, a private transient kernel configuration and a fresh kernel per trusted notebook. `--write` refreshes the checked-in outputs. A notebook is executable code. Inspect any changes before running it.

- [01 · Sensor audit](01-sensor-audit.ipynb) constructs a contingency table, shows the original synthetic frames, compares models and tests the file formats.

The sensor notebook includes executed outputs. Open them with a compatible notebook viewer. Launch an editor with the same Python interpreter to change the code interactively.
