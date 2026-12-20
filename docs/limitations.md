# What an audit can establish

Blindspot is a local research and diagnostics tool for **single-label** classification. It supports precomputed embeddings, classifier outputs and trusted in-process adapters. The bundled student-scale experiments do not qualify it for production safety decisions or constitute an independent peer review.

## Scientific scope

- **Association.** Components are regions in a chosen feature space. A label such as “Lighting Backlit” summarizes enriched discovery metadata. It may reflect a proxy, class mix, missing covariate, sensor or annotation error. A confirmed region can be heterogeneous. Inspection and controlled interventions are still needed.
- **Independence.** Unique sample IDs are necessary but insufficient. Repeated subjects, related images, generated variants, time dependence and model training overlap can invalidate the test. Partition at the appropriate unit. The package has no automatic subject reconciliation or cluster-robust inference.
- **Multiplicity.** The Holm decision controls family-wise error for one prespecified frozen family under valid marginal tests. It provides no protection for searching many representations, seeds, models, teams or time windows against the same labels. The run-to-run and ablation comparisons beyond the primary criterion are exploratory.
- **Uncertainty.** Wilson and percentile bootstrap intervals are marginal. Sparse, selected or constant arms can have misleading empirical coverage. The default test requires at least 20 samples on each side. A status of insufficient or unconfirmed says little about absence of harm. Worst-group accuracy is sensitive to sample size, group definitions and ties.
- **Representation.** Frozen encoders can miss the very information needed for discovery. Normalization, PCA and whitening can suppress low-variance signal or amplify noise. A diagonal mixture assumes conditional coordinate independence. The powered error term is an experimental objective. Its label-free transfer rule may fail even when its training separation is perfect. EM has local optima and iteration limits. Low-dimensional displays distort geometry.
- **Calibration.** A single global temperature cannot correct arbitrary subgroup miscalibration. ECE depends on binning and label prevalence. Positive rescaling leaves class order unchanged in exact arithmetic. A score may remain confident and wrong.
- **Selection.** The heuristic risk discount is not a posterior. Severe errors can be irreducible. The reported experiment is one-shot acquisition with equal additional query counts, fixed training rules and equal-cost labels. It does not show savings under a total cost constraint, variable label effort or repeated retraining.
- **Intervention.** The implementation refits a regularized linear softmax head using normalized frozen features. It supports warm starts and a separate validation set. Encoder fine-tuning, multi-round orchestration and Group DRO training are outside this release. Monitor individual groups and average performance before accepting changes.

## What happened in the studies

Waterbirds is a constructed benchmark with recorded class and background tags, caveats in the label mapping and possible pretraining overlap. Four of ten error-aware mixtures and three of ten standard mixtures reached the 100-iteration limit. Increasing the allowed iterations for the aware fits changed one confirmation status. The main analysis includes all original runs. Temperature scaling slightly worsened mean test ECE. A standard GMM recovered more background mismatches by recall than the error-aware variant.

The 128-label comparison supported the prespecified contrast against random. There was no decisive improvement over entropy or the hybrid without the failure term. Entropy had the higher mean group minimum at 512. Reweighting by class improved the minimum at the expense of average accuracy. Training on the 1,199 audit labels plus 128 random queries outperformed the audited acquisition arm while changing the sample distribution and giving up confirmation. The independent audit has a real opportunity cost.

The CIFAR-10 study used a filtered subset with artificial corruptions, not the complete standard benchmark. The CLINC150 study predicts ten domains after excluding out-of-scope examples. Fine intents are small hidden groups. Conditional association of a partition with an intent does not establish that its confirmed subset is interpretable. The minimum-intent effect compared with random was inconclusive. See [the results and raw artifacts](../results/README.md).

The primary Student intervals cover matched randomization variation conditional on a fixed dataset. Repeated images across seeds are intentional. The stratified bootstrap is a sensitivity check. Neither approach estimates generalization to arbitrary future tasks, user populations or devices.

## Operational scope

The single-user dashboard requires a trusted computer. The registry persists unencrypted copies of numeric inputs, metadata and reports. Jobs are transient. Full snapshots reside in memory. There is no access control system, automatic retention management, monitoring service or remote collaboration. File limits constrain imports but cannot bound all transient allocations. Large PCA fits and exact greedy ranking may dominate runtime. Review [resource measurements](performance.md) and [privacy guidance](../SECURITY.md). The current store favors integrity and inspectability over million-row interactivity.

Supported use is limited to authorized inputs with meaningful ground truth. Errors in labels can look like classifier failures. Failure slices can proxy sensitive traits, and unobserved groups can be missed entirely. Use domain expertise, informed data governance, independent testing and appropriate human review. No output certifies fairness, legal compliance or safety.
