# Blindspot · portfolio kit

## One-sentence description

Blindspot is a local Python and React toolkit that finds recurring classification errors, tests them on independent observations and measures whether targeting new labels improves performance for the weakest groups.

## GitHub summary

Discover and confirm failure slices in image and text classifiers. Import predictions or live model features, inspect local reports, rank unlabeled inputs and reproduce matched experiments against eight acquisition strategies including random and entropy sampling.

Suggested topics include `slice-discovery`, `model-evaluation`, `active-learning`, `calibration`, `pytorch`, `numpy` and `machine-learning`. The package and repository have been prepared locally. There is no live public project link to claim.

## Three résumé drafts

These are candidate descriptions of the work in this repository. This implementation was developed with substantial AI assistance. Adapt each verb to the work you personally performed and can reproduce. Omit an unverified bullet. Avoid attributing an entire generated implementation or independent study to yourself.

- Implemented and tested a NumPy error-aware Gaussian mixture with regularized diagonal EM, label-free transfer and Holm-adjusted confirmation. In 1,000 simulated all-null audits, 29 produced a confirmed slice versus 205 with unadjusted tests.
- Evaluated eight labeling policies on Waterbirds across ten paired randomizations. At 128 new labels, failure-aware selection improved minimum group accuracy by 12.63 points over random, with an inconclusive 0.55-point difference from entropy.
- Optimized acquisition ranking by sharing exact distances across eight policies, reducing median ranking time from 339 to 211 ms on an Apple M5 for 3,795 candidates and 512 queries. Verified identical orders and scores while measuring the memory trade-off.

Evidence for the drafts is in the [null trials](../results/null/summary.json), [paired comparison](../results/waterbirds/acquisition/summary.json), [timing records](../results/profile/kernels.json) and [profile implementation](../benchmarks/profile.py). The result against random assumes 1,199 preexisting audit labels and 600 initial training labels. Keep those costs in the interview discussion. The final bullet describes one kernel on one laptop.

## Presentation materials

- [Technical article](article.md) follows one real slice through testing and a label-budget experiment.
- [Two-minute explanation and five-minute talk](presentation.md) include speaker notes and visual cues.
- [Interview rehearsal](interview.md) covers the derivations, design choices and scaling trade-offs.
- [Architecture and data flow](../docs/architecture.md) traces the research path and the interactive app.
- [Demo walkthrough](../docs/quickstart.md) uses synthetic inputs so a public demonstration need not expose images from restricted datasets.
- [Paper](../research/report.md), [figures](../results/figures) and [complete results map](../results/README.md) support the claims.

## What to do personally before an interview

1. **Derive the fit.** Work through lessons 3–9 of the [guide](../docs/learning-guide.md). Reimplement a two-component EM procedure from a blank file. Compare responsibilities and log densities with [the implementation](../src/blindspot/mixture.py) and [reference tests](../tests/test_discovery.py). Explain why the powered error channel is dropped at inference.
2. **Check the evidence.** Reconstruct the seed-11 component with 30 errors from 65 rows and its disjoint complement. Verify the Fisher tail, the entire eight-value Holm vector and the support rule. Explain which inferences survive changing the family.
4. **Trace the product.** Follow an NPZ from [input checks](../src/blindspot/artifacts.py) through [the store](../src/blindspot/storage.py) and [API](../src/blindspot/api.py) to [the interface](../frontend/src/App.tsx). Explain what data leave each boundary. Run the browser tests and diagnose a deliberately malformed archive.
5. **Own an extension.** Write a protocol and code for one new contribution. Options include grouped confirmation for repeated subjects, a second independent corpus, or a matched fixed-total-cost study. Specify a negative outcome, add tests, preserve all runs, and explain what failed. Use a fresh holdout for any new confirmatory claim.
6. **Document ownership.** Keep a short record of your changes, review decisions, experiments and what the assistant generated. A precise statement such as “I reproduced the baseline, found this discrepancy, designed this control and implemented these tests” is appropriate only once those actions are yours.

Do not claim publication, adoption, peer review, novelty, causal identification, universal superiority, production deployment or cost savings. No such outcome was demonstrated.
