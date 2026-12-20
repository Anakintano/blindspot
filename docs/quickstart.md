# From predictions to a decision

After [installation](installation.md), start with the bundled simulation to learn the workflow. Then replace its arrays with outputs from a classifier you have permission to evaluate.

## 1. Find a systematic failure

```sh
blindspot dashboard --demo --home .blindspot-demo
```

Open [the local app](http://127.0.0.1:8765) and choose the **Axis detector** run. It distinguishes a horizontal from a vertical stripe on 24 × 24 synthetic frames. Backlighting creates an extra edge. The classifier measures variation in column and row means and can mistake glare for a vertical stripe. The model receives neither the answer nor the lighting tag.

- **Overview** reports 62 mistakes in 800 confirmation frames, or 92.25% accuracy. Inspect the group minimum as well as the average.
- In **Failure discovery**, filter to confirmed candidates. The reference run found one region with 62 errors in 137 frames. Open one error and one correct prediction from that region. The description comes from discovery metadata. A Wilson interval describes a single rate. The test compares with the disjoint complement.
- In **Embeddings**, select a row, recolor by outcome and inspect the original image in **Sample inspector**. Projection can distort proximity.
- In **Calibration**, compare the two reliability plots. Scaling optimizes calibration-set log loss. Even a correct temperature fit can worsen held-out expected calibration error.
- In **Active learning**, request 16 samples and export the CSV. The sample ID connects each row to the original pool. A high selection score is a priority for review.
- In **Compare models**, use the original run as reference and the center crop as the other version. The cropped model makes 5 errors on the same 800 IDs. Both models are scored on the original slice membership. This is a synthetic paired demonstration. Reserve new test observations for decisions made after inspection.
- **Reports** downloads a standalone HTML summary or a full JSON document. Review files for identifiers or private content before sharing.

Stop the app with Ctrl+C. The generated audits stay under `.blindspot-demo`. The [walkthrough notebook](../examples/01-sensor-audit.ipynb) repeats the calculation in Python.

## 2. Run an offline audit from a file

```sh
blindspot init sensor
blindspot audit --config sensor/config.yaml --home .blindspot-demo
blindspot recommend --run-id demo --budget 16 --output sensor/queue.csv --home .blindspot-demo
blindspot report --run-id demo --output sensor/audit.html --home .blindspot-demo
blindspot runs --json --home .blindspot-demo
```

Open `sensor/audit.html` in any modern browser. No running service is required. Run IDs are unique within a home. Use `--run-id demo-repeat` for another audit or choose a new private directory. The alternative `python examples/quickstart.py` uses the SDK to generate both reports and compare two classifiers.

## 3. Bring a model

You need a feature vector, an aligned label, and probabilities or logits for each independent labeled example. A class ID alone loses probability information. Store the same column order for every split and the same feature convention for every sample. This example creates the simplest automatic-split archive using the simulation as stand-in data.

```python
from pathlib import Path
import numpy as np
from blindspot.demo import demo_batches

batch = demo_batches()["confirmation"]
np.savez_compressed(
    "mine.npz",
    ids=np.asarray(batch.ids), embeddings=batch.embeddings,
    labels=batch.labels, logits=batch.logits,
)
Path("mine.yaml").write_text(
    "project: my-study\nrun_id: model-1\ndata: mine.npz\n"
    "model_name: Axis detector\ndataset_name: Automatic split\n"
    "class_names: [Vertical, Horizontal]\nseed: 17\nslices:\n  k: 5\n",
    encoding="utf-8",
)
```

Run `blindspot audit --config mine.yaml`. For the UI, use **New audit** to import the NPZ or open the run from the same home. This smaller example splits 800 observations again and omits the candidate pool. Expect different counts. To preserve the original independent roles and enable selection see the [full archive schema](formats.md). For a trusted live model use [the adapters](api.md#live-models).

## 4. Collect labels, refit and evaluate

Run `python examples/label_and_refit.py` to simulate a complete round on fresh data. For your own labels, supply the exact queried ID set and zero-based class indices to `audit.refit_head`. Use a fresh labeled test batch, pass any true group annotations only to `evaluate`, and inspect corrected cases and regressions. See [the SDK example](../examples/waterbirds.py) for a real matched benchmark replay. Avoid reusing confirmation rows to claim independent evidence for improvements suggested by the same audit.
