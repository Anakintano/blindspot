# Finding a classifier’s blind spot is easier than proving which labels will fix it

*An experiment with transferable error slices, independent confirmation and the price of an audit.*

Suppose a classifier is wrong on half the images in a particular cluster. Would you spend your next 128 labels there?

In one Waterbirds run the cluster with the largest error percentage contained just two images. The classifier missed one. Another cluster contained 65 images and 30 errors. Sorting by the largest number on a dashboard would put the first cluster on top. An engineer deciding where to spend review time would probably want to know how often either pattern appears again.

Blindspot separates three tasks people often lump together. Find a candidate region. Check whether its error rate stays high on unseen observations. Then run an intervention to see whether new labels in that region actually help.

## An average depends on the population

Waterbirds combines bird foregrounds with scene backgrounds. The background is strongly associated with bird type during training. The benchmark records four combinations of bird type and background. Those tags let us check whether the classifier succeeds on familiar combinations while failing on less common ones.

A regularized linear classifier on frozen ResNet-18 features averaged 81.89% test accuracy over ten training and audit splits. Reweight exactly the same test predictions by training group proportions and that number becomes 95.40%. The average of the per-run worst group accuracies was 27.17%.

![Group performance before and after additional labels](../results/figures/groups.png)

All three summaries are defensible answers to different questions. A deployment engineer needs to say which population matters. The experiment uses ordinary test accuracy as a constraint and the lowest of the four recorded group accuracies as its primary outcome. The algorithms do not receive those background tags during discovery or selection.

## Learn with information that disappears at inference

Each image comes with a feature vector and a prediction. On a labeled discovery sample, we also know whether it was a mistake. That extra bit is valuable for finding recurring failures. It is unavailable for the next unlabeled input.

Start by normalizing the embeddings, projecting them onto principal components learned on discovery and appending the entropy of the calibrated class probabilities. Fit a diagonal Gaussian mixture to these features. Each component has a prior weight, a center, a variance for each coordinate and an estimated error rate.

For a discovery row let $z$ denote the transformed features and $e$ its error indicator. The unnormalized weight of component $k$ is

$$
\pi_k\,\mathcal N(z;\mu_k,\mathrm{diag}(v_k))
[\theta_k^e(1-\theta_k)^{1-e}]^\lambda.
$$

Normalize these weights across components to obtain responsibilities. Recompute each component's mean, variance and error rate using the responsibilities as weights. Repeat until the objective stabilizes or the iteration limit is reached. Work in log space and floor the variances to keep nearly identical rows numerically manageable.

For new inputs the rule drops the last factor. That is an explicit modeling choice. With a general powered term, simply dropping it need not give the marginal of a normalized joint distribution. A model can cluster discovery errors beautifully and still be unable to recognize those regions from observable features alone.

The implementation is informed by prior slice discovery work including [Domino](https://arxiv.org/abs/2203.14960). The simplified objective and transfer rule are experimental choices. See the [derivations and failure modes](../docs/algorithms.md).

## Make the claim compete with every other candidate

The primary protocol gives the temperature fit 199 observations, discovery 500 and confirmation another 500. Once the family of eight assignment rules is fixed, assign each confirmation example without peeking at its answer. Now compare errors inside each component with its disjoint complement.

Here are the counts for the second cluster from the opening example.

|Seed 11 · component 3|Errors|Correct|
|---|---:|---:|
|Inside|30|35|
|Outside|52|383|

The difference is 46.15% minus 11.95%, or 34.20 percentage points. The one-sided Fisher test asks how often an exchangeable placement of the 82 errors would put at least 30 of them inside this 65-row slice. Holm adjustment accounts for all eight candidate tests. This region survives. The two-image region fails the minimum-support rule.

A later evaluation found 364 errors among 737 test members of the supported region. There is something worth inspecting here. It still does not follow that the mixture recovered a particular background concept or that changing a background would change a prediction. In fact, a plain GMM achieved higher recall for the mismatch concept.

## Freeze the query order, then get answers

The study starts each policy from the same 600 training labels and 3,795 pool candidates within a seed. Selection orders are fixed before the simulator reads selected labels. A budget of 32 uses the first 32 IDs of the same order used for budgets of 128 and 512.

The proposed score combines normalized entropy, estimated failure severity, distance from examples already selected and distance from the initial training set. Severity is zero outside confirmed components. Inside them it discounts the excess error by a factor of $n/(n+20)$ and averages over soft component membership. It is a heuristic, so the experiment includes a matched hybrid that omits this term.

After each batch the same class of linear head is refit. The decision rule was recorded before fitting. At 128 additional labels, the lower endpoint of the paired interval for worst-group change against random had to exceed zero. For overall accuracy it had to exceed minus one percentage point.

![Paired changes against two baselines for ten Waterbirds seeds](../results/figures/seeds.png)

The failure-aware policy reached 39.64% worst-group accuracy. Uniform random reached 27.01%. Across matched runs the difference was +12.63 points, with a 95% interval of +9.57 to +15.69. Overall accuracy improved by 1.14 points. Both conditions passed.

Then comes the comparison that changes the interpretation. Entropy alone reached 39.10%. The difference of +0.55 points had an interval from −2.28 to +3.37. Against the hybrid without failure severity, the interval also crossed zero. At 512 labels entropy had the higher mean minimum.

Repeated seeds tell us about training and selection randomness for this corpus. They do not manufacture ten independent test datasets. The paired sensitivity study resampled images while keeping every policy's predictions for an image together. The substantive interpretation remained similar.

## Account for the labels spent on diagnosis

The phrase “128 additional labels” hides an important decision. The independent audit already uses 1,199 labels. What if the team simply trained on those?

An exploratory comparison gave those observations to the classifier alongside 128 random queries. Minimum group accuracy reached 57.91%, and overall accuracy reached 91.39%. The training mixture changed, and the resulting pipeline lost the independent audit. A team that needs the strongest classifier and a team that needs independently checked failure evidence can reasonably choose different allocations.

For the next experiment, fix total annotation effort in advance, including diagnosis. Give the same starting information to each policy, add an independently sampled final population and ask a practical question about the review process. Did the audit help an engineer make a better intervention than a simpler uncertainty queue?

You can rebuild the main contrast without a GPU or original images. The [full report](../research/report.md) also covers the controlled CIFAR-10 subset, the inconclusive worst-intent result on CLINC150 and the convergence checks. The code keeps the disappointing comparisons available for the same reason it keeps the successful ones. Both affect the decision about what to try next.
