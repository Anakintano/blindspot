# Presenting Blindspot

These scripts use a project voice. Add personal contributions only after completing the [ownership checklist](README.md#what-to-do-personally-before-an-interview). Timing cues are rehearsal targets. The displayed numbers come from the [paper](../research/report.md) and [artifact map](../results/README.md).

## Two-minute explanation

An image classifier can look good overall and fail consistently in one part of its input distribution. On Waterbirds, a classifier trained on frozen image features averaged about 82% test accuracy. Its weakest bird-and-background group averaged just 27%.

Blindspot asks two questions. Can we find a recurring error pattern without being told those background groups? And if we find one, should we spend more labels there?

The software takes embeddings, model outputs and a labeled audit set. A mixture model looks for clusters in representation space and uses information about mistakes during discovery. Once fitted, it can assign new inputs without seeing their answers. Every candidate then faces a separate confirmation sample, with a minimum size rule and a correction for testing several candidates.

For the labeling experiment, eight methods started from the same classifier and candidate pool. A proposed score combined uncertainty, evidence of a failure region, diversity and distance from existing training examples. Each policy got 128 new labels for the main comparison.

Across ten paired runs, the proposed policy improved worst-group accuracy by 12.63 percentage points over random. Against entropy, the difference was only 0.55 points and the interval crossed zero. There is another important cost. The audit already required 1,199 labels. Training on those instead produced a stronger classifier in a separate comparison and gave up the independent diagnostic.

The practical takeaway is to measure the value of finding and explaining a failure separately from the value of targeting labels. The local dashboard and replay notebook let a reviewer check both.

## Five-minute technical presentation

### 0:00–0:40 · An average can hide the problem

*Show the [four group accuracies](../results/figures/groups.png).*

The Waterbirds benchmark pairs bird foregrounds with scene backgrounds. Background is strongly associated with bird type during training. The recorded test groups let us inspect what happens when those signals disagree. A frozen ResNet-18 encoder and a linear head averaged 81.89% overall on the test images. The worst recorded group averaged 27.17%. The experiment hides background groups from discovery and label selection. Those annotations let us check success afterward.

### 0:40–1:30 · Fit a rule that works without labels

*Show the [architecture diagram](../docs/architecture.md) and projection.*

A separate calibration split fits a scalar temperature. On 500 discovery examples, the system normalizes embeddings, learns principal components and appends prediction entropy. It fits a diagonal Gaussian mixture. In the E-step, the component scores also reward compatibility with a binary mistake indicator. In the M-step, weighted counts, means, variances and error rates update the parameters. Lower bounds on variances protect the numerical calculation.

For a new image that mistake indicator is unknown. The assignment rule drops the auxiliary factor and uses the prior and feature densities. This makes a concrete test possible. Can a component found using past mistakes predict an unusually high error rate on new inputs?

### 1:30–2:20 · Test all candidates

*Show the seed-11 dashboard.*

On 500 other observations, one component contains 65 examples and 30 mistakes. Among the other 435 there are 52 mistakes. The error contrast is 34.20 percentage points. The one-sided exact test compares those disjoint counts. Holm correction includes all eight candidates. A different component has a 50% error rate, but only two samples. It remains unsupported.

These tests concern one frozen family. Correlated observations or repeatedly searching new partitions can invalidate the conclusion. Nor does a component automatically recover the dataset's background tag. In the experiment a plain mixture recovered more mismatches while the error-aware one concentrated more actual errors.

### 2:20–3:15 · Freeze a labeling experiment

*Show the query view and [group-minimum curves](../results/figures/worst-budget.png).*

From 600 training labels and the same initial head, eight policies independently rank 3,795 pool examples. The proposed score adds normalized entropy, membership in confirmed high-error regions, distance from previous picks and distance from training anchors. The severity term discounts small groups. Its weights are experimental choices.

The entire selection order is fixed before the simulator retrieves any labels. Prefixes provide matched costs at 32, 128 and 512 queries. Every candidate model is refit on its selected labels with the same feature representation and evaluated on the same 5,794 test images. The declared comparison is at 128 queries. It also requires a lower confidence bound for the overall change above minus one percentage point.

### 3:15–4:10 · Interpret the paired results

*Show the [ten seed differences](../results/figures/seeds.png).*

Failure-aware selection reached 39.64% minimum accuracy versus 27.01% for random. The paired improvement is 12.63 points. Its 95% interval over randomizations runs from 9.57 to 15.69 points. Overall accuracy increased by 1.14 points, satisfying the second condition.

The result against entropy is much less persuasive. The difference is 0.55 points, with an interval from minus 2.28 to plus 3.37. At the larger budget, entropy has the higher mean. Removing the failure term also leaves an inconclusive difference. Repeating randomizations holds the test images fixed. A separate image bootstrap checks sensitivity without resolving external validity.

### 4:10–5:00 · What would change the decision?

*Show [the model comparison](../results/figures/comparison.png).*

The independent audit used 1,199 labels. If the only objective is classifier performance, a plausible alternative is to train on those examples directly. In a separate arm that choice plus 128 random queries reached 57.91% minimum accuracy. It changed the training mix and left no independent audit. A team needs to value the diagnostic output explicitly.

The next experiment would fix the total annotation budget and compare those allocations on a new population. The release already includes per-seed predictions, a verifier independent of the metric implementation and an offline interface. A reviewer can inspect the evidence, reproduce a contrast and challenge the design.
