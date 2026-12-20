# Interview rehearsal

Open a blank editor and work through the questions before reading the answers. Use [the guide](../docs/learning-guide.md) and [reference tests](../tests) to check your derivations. Explain your own role separately from what the repository implements.

## 1. Why choose these algorithms?

A small frozen-feature classifier makes repeated interventions affordable and easier to compare. PCA gives a compact representation fitted only on discovery. Diagonal mixtures offer soft assignment on a new row and an inspectable objective. A one-sided exact test handles integer counts with small expected cells. Holm controls one prespecified family under dependence. Comparing random, entropy, margin, diversity, core-set, BADGE and a matched hybrid checks whether any gain depends on the added failure score.

**Follow-up.** What did you give up? Freezing the encoder limits adaptation. Linear heads might favor some selectors. Hard assignment in testing discards membership uncertainty. Synthetic support checks cannot establish meaningful real-world groups.

## 2. Why prefer a GMM to K-means?

K-means optimizes within-cluster squared distance. A diagonal Gaussian mixture allows different spreads along each coordinate and a separate prior for each component. For two equally distant centers, the tighter, more prevalent or better-oriented component can receive a different posterior probability. The selector can use a soft average of severities. K-means is simpler and can win when geometry is well separated and parameter estimates are noisy. Always report both.

**Follow-up.** With shared spherical covariance and equal priors, the maximum posterior assignment chooses the nearest mean. The soft responsibilities approach a hard assignment as that variance approaches zero away from ties.

## 3. Derive one EM iteration

Write $a_{ik}$ for the log prior plus log feature density plus the powered Bernoulli log factor. Introduce responsibilities $r_{ik}$ summing to one. Jensen's bound on the objective is $\sum_{ik}r_{ik}(a_{ik}-\log r_{ik})$. At equality $r_{ik}=\exp(a_{ik})/\sum_j\exp(a_{ij})$. Subtract the row maximum before exponentiating. With $N_k=\sum_i r_{ik}$, maximize the bound by setting $\pi_k=N_k/n$, the mean to the weighted average of features, each variance to the weighted squared residual, and the error rate to the weighted average of the binary mistakes. Apply the parameter constraints.

**Follow-up.** Why omit the error channel on new rows? A true mistake is unknown before annotation. Omitting the factor is a deliberate transfer rule. For a powered objective it is generally different from summing a normalized joint over the unseen error. See [the mixture](../src/blindspot/mixture.py).

## 4. How does covariance regularization help?

A component can concentrate almost entirely on one point and drive its variance toward zero. Its density can then diverge. Bound the diagonal entries below by a positive floor in standardized coordinates. This keeps log determinants and divisions well defined over ordinary finite inputs. Compute residuals about the weighted mean to avoid catastrophic cancellation. Retain the previous geometry for extremely low effective mass, floor the mixture weight and report the convergence trace.

**Follow-up.** What can stop increasing? The exact constrained EM bound has a monotonicity argument. Emergency empty-component handling and finite precision can interfere. Hitting the iteration cap does not prove convergence. In Waterbirds, increasing the cap changed one confirmation status in the aware models.

## 5. How do you avoid data leakage?

Partition by stable source identity first. Reserve distinct initial training, tuning, calibration, discovery, confirmation, pool and final test sets. The tuning allocation was left unused in the primary analysis. Fit the temperature on calibration only. Learn axes and component geometry on discovery. Transfer without labels, then reveal confirmation errors for the fixed tests. Rank the pool before obtaining selected labels. Join hidden groups only for evaluation. Fix the protocol before test comparisons.

**Follow-up.** Where could contamination remain? Two files can depict the same subject. Pretraining overlap may be unknown. Repeated work on a public test set leaks information through researcher choices. Use subject, time or site groups and independent replication. IDs and hashes alone cannot guarantee independence.

## 6. How is an apparent failure validated?

Freeze assignments. Conditional on $N$ observations and $E$ errors, under the exchangeability null a size-$n$ component's error count has a hypergeometric distribution. For the observed count $a$, use `sf(a - 1)`. Compare with the disjoint complement, require positive excess, require support on both sides and apply Holm across every candidate including unsupported ones with $p=1$. A Wilson interval describes a rate. A separate within-arm bootstrap describes the excess. Both are marginal.

**Follow-up.** Why can a 50% failure rate be unsupported? One error among two observations remains highly uncertain. Why not search more settings after seeing confirmation? Each search changes the family and the selection procedure. Use a new holdout or account for the complete search prospectively.

## 7. Why is random sampling a strong baseline?

It covers the candidate distribution in expectation, does not require calibrated uncertainty or useful embeddings and can avoid a policy's fixation on redundant outliers or mislabeled points. It can still undersample rare groups. Use matched starting data, repeated seeds, identical retraining and a fixed test set. A second comparison against an inexpensive uncertainty baseline is essential.

**Follow-up.** Why were entropy and margin identical in the binary experiment? Both order samples by distance from one-half under two-class probabilities up to ties. This property fails for more classes.

## 8. How is labeling efficiency measured?

At each fixed additional budget, compute the worst and average accuracies within each seed and form paired differences. Normalize trapezoidal area under the budget curve by the maximum budget. It weighs wide budget intervals more heavily. The primary comparison at 128 queries favored failure-aware sampling over random by 12.63 percentage points. Against entropy it was +0.55 points with an interval spanning zero.

**Follow-up.** Can you say how many labels the method saves? No. The study measures performance at a few additional budgets with a common 1,199-label audit. A savings study would prespecify a target, count actual annotation time and report arms that never reach it. See [intervention costs](../research/interventions.md).

## 9. How do you balance subgroup performance against the average?

Commit to the primary group metric, an acceptable average loss, and an evaluation population. The primary comparison required a lower 95% bound above zero for minimum-group change and above minus one percentage point for overall change. Both passed versus random. The class-balanced variant reached a higher worst group with lower overall performance, so it illustrates the importance of explicit trade-offs.

**Follow-up.** Why is an audit's worst slice different from the benchmark's worst group? The first is a minimum over adequately supported, learned confirmation slices. The second uses every observed recorded evaluation group on a different test population.

## 10. How does cost scale?

For $n$ rows of width $d$, thin SVD costs order $nd\min(n,d)$. Diagonal EM for $K$ components, $q$ reduced dimensions and $I$ iterations costs order $InKq$ with $nK$ responsibilities. Exact greedy ranking for a pool of $m$ rows, $a$ anchors and $b$ picks costs order $md(a+b)$ plus prediction and risk computation. Update a vector of nearest distances. For BADGE use the identity $\langle uv^\top,st^\top\rangle=(u^\top s)(v^\top t)$ to avoid storing a gradient matrix per candidate.

**Follow-up.** What did the profile show? Sharing geometry reduced median ranking time across eight policies from 338.86 to 210.80 ms with traced peak memory rising from 39.8 to 54.7 MiB. The [profile](../docs/performance.md) excludes refitting and device memory. Timing one kernel does not measure the speed of the whole application.

## 11. What would have to change for millions of observations?

Keep immutable partitions and stable IDs, batch feature extraction into versioned shards, and fit a training-only incremental or randomized reduction with measured approximation error. For a batch EM iteration, stream responsibilities and accumulate mergeable per-component counts, means and centered sums of squares. Persist fitted parameters, then transfer and aggregate confirmation counts in independent chunks. Preserve subject-level split constraints and the same family of tests.

Replace exhaustive acquisition with a tested shortlist or approximate nearest-neighbor index if the budget warrants it. Measure overlap of selected IDs, downstream quality, rare region recall, latency and peak RSS against exact smaller cases. Keep thumbnails and predictions in separately paged storage. Fetch only rows visible in the browser, use a density display with sampled point overlays and give the user a precise count query.

**Follow-up.** Can it do this today? The existing research path memory-maps features and bounds ranking caches. Full SVD, exact greedy passes and snapshot hydration still limit scale. The design above is a proposal. No million-row interactive benchmark is claimed.

## Questions to rehearse without notes

- If a scalar temperature preserves predictions, why might the queue change?
- Can class reweighting improve group accuracy without any discovered slices?
- What data would be needed to support a causal explanation about the background?
- Why might the within-domain intent association be significant even for a semantically unhelpful partition?
- Which result would convince you to use entropy alone, and which would justify paying for an independent diagnostic?
- What did you personally implement, what was generated, and what independent result can you reproduce live?
