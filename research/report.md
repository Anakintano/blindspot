<!-- sheet Findings -->
# Can confirmed error slices guide labeling?

**Blindspot · Technical report 01 · December 2026**\
A local study of frozen image and text classifiers

## 1. Abstract

A classifier can be accurate on most inputs and systematically wrong on a minority. We ask whether independently confirmed error regions identify useful examples to label. We fit a diagonal mixture on discovery data, test every candidate against its complement on a separate sample and apply the frozen rule without pool labels. We compare eight acquisition policies with a common initial classifier.

On Waterbirds, across ten paired randomizations, acquiring 128 examples with our fixed score improved worst-group accuracy by **12.63 percentage points** over random selection (95% Student interval 9.57 to 15.69). Overall accuracy improved by 1.14 points. The worst-group difference from entropy was 0.55 points (−2.28 to 3.37). The evidence supports the prespecified comparison with random selection. It leaves the incremental benefit of confirmed severity unresolved.

![Accuracy on each Waterbirds test group before and after adding failure-aware queries](../results/figures/groups.png)

*Figure 1. Mean and one sample standard deviation over ten runs. Parentheses give test counts. The weakest group improves, while landbirds on water lose 2.31 points.*

> The cost of diagnosis changes the decision. Giving the 1,199 audit labels to a classifier for training produced a higher minimum group accuracy than reserving those labels for audit. This intervention uses a different training distribution and forgoes independent diagnosis.

<!-- sheet Research question -->
## 2. Introduction

Consider an image model trained mostly on waterbirds against water and landbirds against land. A developer sees 81.89% test accuracy. Breaking down the same predictions by bird and scene reveals 27.17% accuracy for waterbirds on land. Both numbers average ten initial classifiers in this study. In ordinary use the developer may lack scene annotations, or even the idea that the scene matters.

Three questions have different answers. Can a procedure nominate examples with high error? Do the patterns repeat on fresh labeled data? Does acquiring more examples from these regions improve the model? A concentrated error can reflect ambiguity, corrupted labels or missing features. None implies that another label is valuable.

## 3. Problem formulation

For a frozen classifier let $x$ be an input, $u(x)$ an embedding, $z(x)$ a logit vector, $y$ the class and $e=1\{\arg\max_c z_c(x)\ne y\}$ its mistake indicator. A discovery rule produces $K$ soft memberships $r_j(x)$. A hard slice assigns the largest membership, breaking ties by first index.

A policy selects $B$ pool IDs using only observable inputs and prior audit evidence. A common training algorithm fits a new head after the reveal. For evaluation-only group $g$, define

$$
A_g(f)=\frac{1}{n_g}\sum_{i:G_i=g}1\{f(x_i)=y_i\},\qquad W(f)=\min_g A_g(f).
$$

Compute the minimum within each run and then average paired policy differences. Overall accuracy $A$ weights every test row equally. The training-prevalence-weighted score is a distinct estimand. A learned slice, a true mistake and a predefined evaluation group can overlap, but they are different events.

## 4. Related work

Domino [1] models embeddings, labels and predictions jointly for slice discovery. Spotlight [2] searches for high-loss neighborhoods. GEORGE [3] connects inferred subclasses to robust learning. Group DRO [4] optimizes known group risks, while Just Train Twice [5] emphasizes mistakes. Our study combines a simpler auxiliary channel, honest confirmation and a heuristic acquisition rule. We claim no new general-purpose estimator, priority or reproduction of these complete methods.

<!-- sheet Fitting the partition -->
## 5. Background

We use a fixed feature extractor followed by a linear softmax head. Unit length removes absolute feature norm, which may itself carry information. Calibration fits a positive temperature $T$ on a separate split [6]. For inverse temperature $\beta=1/T$, the second derivative of mean log loss equals the average logit variance under the scaled probabilities. We bisect the derivative on $[0.01,100]$. In exact arithmetic this preserves argmax.

On discovery rows, center unit features, fit principal axes by thin SVD and retain 12 scores for Waterbirds. Append predictive entropy divided by $\log C$ for $C$ classes. Standardize each coordinate using discovery moments. Future rows always use these same axes, centers and scales. Write $v_i$ for the resulting vector.

## 6. Proposed methodology

### 6.1 An auxiliary error channel

With mixture weights $\pi_j$, diagonal variances $s_j^2$ and error parameters $\theta_j$, maximize the following objective on discovery only.

$$
L=\sum_i\log\sum_{j=1}^K\pi_j\,\mathcal N(v_i;\mu_j,\mathrm{diag}(s_j^2))\left[\theta_j^{e_i}(1-\theta_j)^{1-e_i}\right]^\lambda.
$$

We use $\lambda=2$. At one this is a joint likelihood under conditional independence. At zero it reduces to an ordinary mixture. For general powers the expression need not integrate to one. We optimize it as a weighted objective. Comparisons of its absolute value across different powers are inappropriate.

Initialize by seeded k-means++ and Lloyd steps. The EM-style bound [7] follows by inserting weights $q_{ij}$ summing to one inside the logarithm and applying Jensen's inequality. At equality, normalize the summands over $j$ in log space. For $N_j=\sum_i q_{ij}$, maximizing the weighted complete objective gives

$$
\pi_j=N_j/n,\quad \mu_j=\frac{\sum_iq_{ij}v_i}{N_j},\quad
\theta_j=\frac{\sum_iq_{ij}e_i}{N_j},\quad
s_{jh}^2=\max\left(\epsilon,\frac{\sum_iq_{ij}(v_{ih}-\mu_{jh})^2}{N_j}\right).
$$

We use $\epsilon=0.001$, clip error probabilities away from zero and one, and preserve earlier Gaussian parameters for negligible mass. Stop at a mean objective change at most $10^{-6}$ or 100 iterations. Iteration limits and local optima remain relevant. Transfer **drops** the error channel and normalizes only prior times feature density. This is an explicit prediction rule for unlabeled rows.

<!-- sheet Confirmation and intervention -->
### 6.2 Confirmation without reusing discovery outcomes

For a frozen slice with $n$ of $N$ confirmation observations, $a$ mistakes inside and $E$ total, test increased error against its disjoint complement. Conditional on the margins and exchangeability under the null, the one-sided Fisher tail is

$$
p=\sum_{h\ge a}\frac{\binom{E}{h}\binom{N-E}{n-h}}{\binom{N}{n}}.
$$

If either side has fewer than 20 rows, keep the hypothesis in the family with $p=1$ and mark its evidence insufficient. For ordered tests, Holm [8] uses $\tilde p_{(j)}=\min(1,\max_{i\le j}(K-i+1)p_{(i)})$. Confirm a positive error excess only when $\tilde p\le .05$. Correction covers one frozen audit. We also report marginal Wilson intervals and 2,000 within-arm bootstrap draws for error differences. The descriptive intervals do not decide confirmation.

### 6.3 Choice of additional labels

Let $\Delta_j$ be the observed excess error over the complement. Define $h_j=1\{j\text{ confirmed}\}\max(0,\Delta_j)n_j/(n_j+20)$. This reliability discount is heuristic. Membership-weighted severity is $F_i=\sum_j r_{ij}h_j$. With normalized entropy $U_i$ and $D(i,S)$ equal to half the nearest Euclidean distance between unit vectors, greedily maximize

$$
0.35 U_i + 0.40 F_i + 0.15 D(i,S) + 0.10 D(i,A).
$$

Here $S$ contains earlier selections, $A$ contains original training rows and empty-set distance is one. The hybrid removes severity. Other policies use random order, entropy, smallest top-two margin, within-batch farthest-first, anchored greedy core-set [9] and BADGE-style gradient diversity [10]. The latter uses an argmax pseudo-label and seeded squared distances between factored last-layer gradients, excluding the bias.

The distance between gradient factors can be computed without an $nC d$ tensor. For class residual $a_i=p_i-\mathrm{onehot}(\hat y_i)$, the inner product of two outer products factors as $(a_i^\top a_j)(u_i^\top u_j)$. This reduces distance updates to linear cost in $C+d$ per pool row.

### 6.4 Improvement

Refit a new head by L-BFGS on mean multinomial negative log likelihood plus $0.001\lVert W\rVert_F^2/2$ with free intercept. Alternative fits use inverse class frequency or $1+3F_i$ on original and newly labeled rows. Normalize sample weights to sum to one. The encoder remains frozen. We score a single batch acquisition, with no feedback between queries.

<!-- sheet Design and decision rule -->
## 7. Experimental design

### 7.1 Seven roles per randomization

|Role|Waterbirds|CIFAR subset|CLINC150|
|:--|--:|--:|--:|
|Initial training|600|2,500|1,200|
|Tuning reserve, unused|400|500|500|
|Candidate pool|3,795|9,000|13,295|
|Temperature calibration|199|500|500|
|Slice discovery|500|1,250|1,250|
|Independent confirmation|500|1,250|1,250|
|Final test|5,794|9,692|4,500|

*Table 1. Disjoint row counts after duplicate control. A tuning role is reserved for optional stopping rules.*

Waterbirds v1 [4, 11] combines bird foregrounds with scenes. The four evaluation groups cross the distributed bird and background categories. We checked foreground and scene identifiers, source IDs and exact decoded-image hashes. No repeated input was retained. The 4,795 training and 1,199 validation examples were permuted separately. Official test order stayed fixed.

We used ImageNet ResNet-18 [12] pooled features with the published transform. An alternative cross-modal encoder [13] changes the discovery feature space only. Hidden group annotations and filenames never enter training, discovery, confirmation or ranking. Within each seed, freeze all rankings first. Reveal only each policy's nested prefixes of 32, 128 and 512 labels. Calibrate each refit on the original calibration split. The separate audit-cost arm has no calibration.

### 7.2 Decision fixed before fitting

The primary comparison is failure-aware minus random at 128 Waterbirds labels. For each of $W$ and $A$, take ten paired differences $d_s$ and report $\bar d\pm t_{.975,9}\,\mathrm{SD}(d_s)/\sqrt{10}$. Require the lower limit to exceed zero for $W$ and −1 percentage point for $A$. The latter margin is a study choice. A single prespecified conjunction avoids selecting a winning budget after evaluation.

Seeds are 11, 23, 37, 41, 59, 67, 73, 83, 97 and 101. Secondary studies use the first five. Variability describes randomization on a fixed corpus, conditional on the feature cache. The secondary comparisons, sensitivity checks and ablations are exploratory. The base audits preceded the detailed intervention notes. The primary score, weights, decision and partitions were already frozen.

<!-- sheet Held-out discovery -->
## 8. Results

### 8.1 Confirmation can transfer without identifying every mismatch

The initial model averaged **81.89%** overall, or 95.40% if group accuracies are weighted by their training proportions. These averages refer to the same test predictions. Changing the weighting hides much of the minority failure.


*Figure 2. The 5,794 test images, seed 11. Axes fitted on discovery. The two-dimensional projection discards information used by the actual assignment.*

For example, component 3 (zero-based) had 30 errors among 65 confirmation rows (46.15%, Wilson 34.59–58.15%) versus 52 among the other 435 (11.95%). The estimated difference was 34.20 points, with a marginal bootstrap interval of 21.43 to 46.12 points and Holm-adjusted $p=6.09\times10^{-9}$. On test it had 364 errors among 737 members. Component 7 showed one error among two confirmation rows and remained unsupported.

Across ten runs, the aware mixture confirmed 18 of 80 candidates. Eleven had insufficient support. Applying Holm to all 80 original aware hypotheses together retained 14, a later sensitivity check. Component numbers have no cross-run semantic identity.

> The seed-11 slices recover a partly overlapping event. A latent component can have reliable excess error and still miss many mismatched scenes. The images carry recorded labels, not a causal intervention on the same bird under both backgrounds.

<!-- sheet Recovery and calibration -->
### 8.2 What gets flagged

![Mistake and mismatch recovery for the five discovery methods](../results/figures/recovery.png)

*Figure 3. Test counts pooled over ten randomizations. Repeated images are not independent observations. The random partition never confirmed a region.*

The aware rule flagged 20.66% of test predictions. It captured 5,584 of 10,495 mistakes at 46.65% precision. The ordinary mixture flagged 30.44% and captured 6,413 mistakes at 36.36% precision. Its mismatch recall was also higher (47.66% vs 31.07%). The auxiliary channel traded coverage for error concentration on this task.

### 8.3 Uncertainty and error

![Reliability chart and predicted confidence histogram before and after scaling](../results/figures/calibration.png)

*Figure 4. Pooled test frequencies in ten equal-width bins. The binary model has no confidence under 50%. The dashed diagonal represents ideal top-label reliability.*

Across seeds, mean top-label ECE **rose** from 0.0129 to 0.0165. Test NLL rose from 0.3940 to 0.3962 and multiclass Brier from 0.2515 to 0.2518. A calibration loss minimized on 199 examples need not improve these held-out quantities. Proper scores and ECE measure different aspects of prediction quality.

<!-- sheet Acquisition curves -->
### 8.4 What the labeling budget buys

![Mean worst-group accuracy as a function of the budget](../results/figures/worst-budget.png)

*Figure 5. Mean of per-run minima. Markers are measured budgets. Segments interpolate between measurements. Binary entropy and margin agree in query order.*

![Mean test accuracy as a function of the budget](../results/figures/overall-budget.png)

*Figure 6. Ordinary test-row accuracy with a narrower vertical scale. Every policy shares its initial model, candidate pool and 1,199 preexisting audit labels.*

At 32 labels, failure-aware selection reached 29.95% minimum group accuracy versus 30.26% for entropy. At 512 labels it reached 47.20% versus 48.15% for entropy. Under the fixed protocol there is no general ordering that favors the more complex policy. An extra 384 queried labels after 128 also failed to increase overall accuracy for either of these two methods.

<!-- sheet Paired contrasts -->
### 8.5 The registered comparison

|Policy|Minimum at 128|Overall at 128|Minimum area|Overall area|
|:--|--:|--:|--:|--:|
|Random|27.01 ± 3.91|81.52 ± 1.05|26.97|81.52|
|Entropy|39.10 ± 4.28|82.49 ± 0.82|41.01|82.38|
|Margin|39.10 ± 4.28|82.49 ± 0.82|41.01|82.38|
|Diversity|26.54 ± 3.14|81.20 ± 1.47|27.18|81.54|
|Core-set|28.30 ± 4.31|81.34 ± 1.25|28.58|81.45|
|BADGE|35.11 ± 4.15|82.05 ± 1.58|36.62|81.97|
|Hybrid|38.52 ± 4.36|83.05 ± 0.99|40.65|82.64|
|Failure-aware|39.64 ± 4.16|82.66 ± 1.23|40.87|82.33|

*Table 2. Test accuracy in percent, mean ± sample SD. Normalized trapezoid area includes budget zero and divides by 512. It weights the wide 128–512 interval heavily.*

![Seed-to-seed changes for failure-aware selection versus random and entropy](../results/figures/seeds.png)

*Figure 7. All ten worst-group contrasts against random were positive. Four contrasts against entropy were negative.*

Failure-aware acquisition improved minimum accuracy by 12.63 points (9.57, 15.69) and overall accuracy by 1.14 (0.57, 1.71) relative to random. Both primary conditions passed. Relative to entropy, the changes were 0.55 (−2.28, 3.37) and 0.17 (−0.45, 0.80). Relative to the hybrid, the changes were 1.12 (−1.65, 3.90) and −0.39 (−1.06, 0.28). The intervals do not establish a consistent benefit from severity.

<!-- sheet Sensitivity across tasks -->
### 8.6 Controlled visual shift and hidden intents

**CIFAR-10 subset.** We excluded 308 test IDs in the ciFAIR duplicate lists [14], sampled 15,000 training IDs and retained 9,692 filtered test images. Assign exactly one condition per image. Training-source probabilities are 80% clean and 5% per corruption. Evaluation probabilities are equal. A seeded transformation applies blur (radius 1.6), additive Gaussian noise (SD 45/255), brightness ×1.65 or contrast ×0.25. This is a new controlled subset inspired by corruption testing [15]. It differs from CIFAR-10-C.

|Test condition|Count|Initial accuracy|Failure-aware, 128|
|:--|--:|--:|--:|
|Clean|1,921|77.76%|77.38%|
|Blur|1,919|29.30%|29.51%|
|Noise|1,911|22.34%|26.04%|
|Brightness|1,968|68.85%|68.60%|
|Contrast|1,973|51.08%|50.86%|

*Table 3. Mean test accuracy by injected condition over five randomizations.*

Worst-condition accuracy improved by 3.51 points versus random (0.93, 6.08) but only 0.76 versus entropy (−0.71, 2.23). The confirmed union recovered 41.26% of corrupted rows. Corruption itself has an 80% base rate by design.

![Worst-condition and worst-intent accuracy after equal-budget queries](../results/figures/secondary.png)

*Figure 8. Separate studies with five seeds each. Points show the mean, bars one sample SD. Both use 12 components and 16 principal coordinates. The two group minima have different sampling uncertainty.*

<!-- sheet Text and diagnostic controls -->
**CLINC150 domain classification.** The supervised classes are ten domains. The 150 in-scope intents are hidden evaluation groups [16]. We removed five duplicate utterances after Unicode, case and whitespace normalization. Frozen MiniLM sentence features [17] represent original texts. Every test intent has 30 rows. The setup tests finer group structure within broad labels. It does not score official intent classification or out-of-scope rejection.

Condition on domain $D$. For partition $S$ and intent $I$, compute empirical conditional mutual information in nats as $H(S,D)+H(I,D)-H(D)-H(S,I,D)$. Hold $S$ fixed and permute intent within domain 499 times. The rank p-value counts ties and adds one to numerator and denominator. This preserves the many sparse cells responsible for positive finite-sample bias.

|Seed 11|Partition|Null mean|Confirmed flag|Null mean|
|:--|--:|--:|--:|--:|
|Aware GMM|0.662|0.067|0.236|0.016|
|GMM|0.711|0.070|0.274|0.016|
|K-means|0.781|0.109|0.185|0.017|
|Errors only|0.828|0.132|0.069|0.017|
|Random|0.192|0.193|0.000|0.000|

*Table 4. Observed conditional information and the average over within-domain permutations, in nats.*

The aware partition and its binary flag both exceed all sampled null values ($p=.002$). Several simpler partitions carry at least as much fine-intent information. Dependence can reflect surface vocabulary, so this evidence alone cannot establish that a human would find a slice meaningful.

The weakest-intent contrast against random was −0.67 points (−7.47, 6.13) while overall improved by 0.80 (0.45, 1.14). At 512 labels the mean minimum was 14.67% for failure-aware selection versus 36.67% for BADGE. Binary results do not transfer reliably to the ten-class task.

### 8.7 Negative and positive controls

A separate simulation uses six noisy one-hot clouds, 500 discovery and 500 fresh confirmation rows. At constant error probability 0.12, at least one unadjusted test passed in 205 of 1,000 trials. Holm confirmed any slice in 29 trials (2.9%, Wilson 2.03–4.13%). Raising one cloud's error probability to 0.45 produced 998 trials with a confirmation. Pooled planted-cloud precision and recall were 92.58% and 99.37%. These checks exercise the implementation under favorable exchangeability and separability assumptions.

<!-- sheet Component analysis -->
## 9. Ablation studies

### 9.1 Which parts changed selection?

![Ablation deltas against the registered acquisition score](../results/figures/ablations.png)

*Figure 9. Configuration minus reference at 128 labels. The points show paired means and the whiskers unadjusted 95% Student intervals. Settings are correlated and exploratory. The top rows change discovery, the lower rows change the queue.*

Removing query entropy reduced worst-group accuracy by **7.07 points**. Removing the discovery error channel increased it by 0.48 (−1.56, 2.53). Substituting OpenCLIP features changed the mean by +1.00 (−3.49, 5.48) and logits by +1.21 (−1.76, 4.19). These changes alter the selected examples substantially. OpenCLIP retained 67.2 of the reference 128 IDs on average. We cannot identify a reliably superior representation.

Using the lower bootstrap limit for severity changed minimum accuracy by −1.14 points. Increasing severity adaptively by the reciprocal of its largest value, capped at tenfold, changed it by −2.98. Dropping diversity changed it by +0.08. No variant replaced the primary policy.

<!-- sheet Intervention costs -->
### 9.2 Weighting and the opportunity cost of an audit

![Refits compared with the original head and an alternative use of the audit budget](../results/figures/comparison.png)

*Figure 10. Marginal 95% Student intervals across ten seeds. The dotted lines show initial performance. Weighted refits use the same 128 failure-aware IDs. The starred alternative spends the audit labels directly on training.*

With the queried examples held fixed, slice weighting reached 43.47% minimum and 82.53% overall. The minimum increased 3.83 points relative to uniform fitting (2.54, 5.12). Inverse class frequency reached 56.88% minimum but reduced overall accuracy to 78.11%, a 4.55-point loss relative to the same queries with uniform training.

A separate ERM fit used the 600 initial rows, the 1,199 labeled audit rows and the same 128 random queries. It achieved **57.91% minimum and 91.39% overall**. The audit has 599 mismatches among 1,199 rows. The training source has just 240 among 4,795. This exploratory policy changes both the number and distribution of examples used to fit the head. Its score exposes the opportunity cost when validation labels are available to train on. It leaves no independent audit on those examples.

### 9.3 Convergence and paired sensitivity

Four aware and three ordinary Waterbirds mixtures reached the 100-iteration cap. Increasing the aware cap to 500 gave convergence in all ten runs, changed one confirmation status and retained 121.4 of 128 selections on average. The minimum changed by +0.48 points (−0.54, 1.51). The original fits are retained. All 540 classifier records in the three main intervention studies report solver convergence.

A later check resampled test images within group and paired seed indices in 5,000 draws, sharing multiplicities across policies. Central percentile limits for worst-group changes were 9.58 to 15.87 points versus random and −2.17 to 2.99 versus entropy. The finding is conditional on this population and group mix.

<!-- sheet Interpretation -->
## 10. Discussion

Uncertainty appears to explain much of the gain over uniform selection. In Waterbirds, random queries contained 6.9 mismatched examples on average out of 128. Entropy selected 30.6 and failure-aware selection 26.8. Dense errors can include nearly interchangeable points. A label near a decision boundary may be more useful.

Benchmark against entropy before spending labels. Independent diagnosis may justify a reserved audit even if its recommendations perform similarly. A team focused on accuracy alone should also measure the cost of withholding training labels.

## 11. Limitations

- **Targets.** Waterbirds is a composite benchmark with known class-mapping caveats [4]. Recorded mismatches are an evaluation proxy. A fixed frozen encoder can entangle foreground and context. Pretraining overlap and semantic duplicates remain possible.
- **Evidence.** Ten randomizations share a test corpus. A t interval describes this design, with a small sample of randomizations. The crossed bootstrap is exploratory. Minima over small, switching groups can be unstable. Candidate testing assumes exchangeable errors under the null. Correlated people, videos or documents require appropriate splits and tests.
- **Scope.** One batch, chosen regularization, no encoder fine-tuning and a fixed mixture initialization procedure limit extrapolation. We did not run full Domino, Spotlight, JTT or oracle Group DRO. Those methods remain open comparisons.
- **Interpretation.** Descriptive metadata associations can reflect proxies or artifacts. No human study or deployment trial has evaluated usefulness. Labeling cost is counted in examples, without adjustment for difficulty or adjudication.

## 12. Ethical considerations

Avoid inferring sensitive identities from clusters. Review examples only with a valid reason, minimize exported attributes and disclose uncertainty. Blindspot does not certify fairness, safety or compliance. An unconfirmed subgroup can still require attention. Do not silently replace labels or remove hard examples. Keep licensed image data local and respect provenance restrictions.

## 13. Future work

Preregister a prospective multi-round comparison against entropy and gradient diversity. Vary the share of a fixed total label budget devoted to auditing. Hold out a new site or time period, measure labeling time and ask reviewers whether the descriptions are actionable [18].

<!-- sheet Sources -->
## 14. References

Entries link to papers, distribution records or primary implementation documentation. Dates for preprints refer to first posting. Additional comparisons appear in `research/literature.md` and `research/comparison.md`.

1. Eyuboglu et al. (2022). [Domino. Discovering systematic errors with cross-modal embeddings](https://arxiv.org/abs/2203.14960).
2. d'Eon et al. (2021). [The Spotlight. A general method for discovering systematic errors in deep learning models](https://arxiv.org/abs/2107.00758).
3. Sohoni et al. (2020). [No subclass left behind. Fine-grained robustness in coarse-grained classification problems](https://arxiv.org/abs/2011.12945).
4. Sagawa et al. (2019). [Distributionally robust neural networks for group shifts](https://arxiv.org/abs/1911.08731). See also the authors' [Waterbirds and mapping notes](https://github.com/kohpangwei/group_DRO).
5. Liu et al. (2021). [Just train twice. Improving group robustness without training group information](https://arxiv.org/abs/2107.09044).
6. Guo et al. (2017). [On calibration of modern neural networks](https://arxiv.org/abs/1706.04599).
7. Dempster, Laird and Rubin (1977). [Maximum likelihood from incomplete data via the EM algorithm](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x).
8. Holm (1979). [A simple sequentially rejective multiple test procedure](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf). Scandinavian Journal of Statistics 6, 65–70. [Fisher test conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fisher_exact.html) and [Wilson intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).
9. Sener and Savarese (2017). [Active learning for convolutional neural networks. A core-set approach](https://arxiv.org/abs/1708.00489).
10. Ash et al. (2019). [Deep batch active learning by diverse, uncertain gradient lower bounds](https://arxiv.org/abs/1906.03671).
11. WILDS. [Waterbirds dataset implementation and provenance](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/waterbirds_dataset.py). CUB-200-2011 and Places backgrounds. Research and educational use only.
12. He et al. (2015). [Deep residual learning for image recognition](https://arxiv.org/abs/1512.03385). [ResNet-18 weights and transform](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
13. Radford et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). Our encoder uses the [OpenCLIP B/32 checkpoint](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K).
14. [Toronto CIFAR-10 distribution](https://www.cs.toronto.edu/~kriz/cifar.html). Barz and Denzler (2019). [Do we train on test data? Purging CIFAR of near-duplicates](https://arxiv.org/abs/1902.00423). [Duplicate lists](https://github.com/cvjena/cifair/tree/master/meta).
15. Hendrycks and Dietterich (2019). [Benchmarking neural network robustness to common corruptions and perturbations](https://arxiv.org/abs/1903.12261).
16. Larson et al. (2019). [An evaluation dataset for intent classification and out-of-scope prediction](https://aclanthology.org/D19-1131/). [CLINC150 data and CC BY 3.0 terms](https://github.com/clinc/oos-eval).
17. Reimers and Gurevych (2019). [Sentence-BERT](https://arxiv.org/abs/1908.10084). [MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
18. Johnson et al. (2023). [Where does my model underperform? A human evaluation of slice discovery algorithms](https://arxiv.org/abs/2306.08167).

<!-- sheet Compute and reproducibility -->
## 15. Reproducibility appendix

### 15.1 Environment and measured costs

Apple M5, 16 GiB unified memory, macOS 26.5.1, Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.16.0. The preparation jobs used MPS, batch size 32 and four CPU threads. Cached-feature runs used CPU linear algebra with the Accelerate thread limit set to two.

|Workload|Waterbirds|CIFAR subset|CLINC150|
|:--|--:|--:|--:|
|Encoder loop, seconds|85.67|43.48|4.13|
|Preparation peak RSS, MiB|718|911|707|
|Sampled MPS driver max, MiB|1,435|1,105|1,057|
|Initial head fit, ms|9.38|70.01|24.74|
|Test head logits, ms|5.25|8.94|3.28|
|All five audits, seconds|0.21|0.56|0.32|
|Acquisition study, seconds|0.88|4.04|2.66|
|Acquisition peak RSS, MiB|307|504|429|

*Table 5. Head and experiment times average over seeds. Encoder loops exclude downloads and model load. Waterbirds includes two encoders. Memory high-water marks are process-specific. Driver samples may overlap RSS.*

![Timings and traced peak allocations for four kernel comparisons](../results/figures/resources.png)

*Figure 11. Alternating-order kernel timings on seed 11. Times and memory were measured separately. The optional cached ranking path spends more memory to avoid repeated work. Headline experiments preserve the original independent measurements.*

<!-- sheet Artifact map -->
### 15.2 Verification and replay

The first command works offline. Review data terms before fetching inputs. Use `docs/installation.md` for exact replay. On other hardware change the device, omit `--check` and `scripts.check_replay`, and compare estimates.

```sh
python scripts/verify_results.py
python scripts/reproduce.py --prepare --device mps --check --null
python -m scripts.check_replay
python scripts/verify_results.py --results .local/replay --cache .local/data
python -m scripts.figures --results .local/replay
python -m benchmarks.trace --results .local/replay
python -m scripts.verify_fits --results .local/replay
```

Replay matched 16 cache columns, 4,305 arrays including dense logits, 2,000 simulation records and 218,361 JSON values. Timings vary. For 17 zero-event intervals the replay corrected Wilson lower bounds to zero (maximum change 2.21 × 10⁻¹⁷). Decisions were unchanged. See `results/verification/records.json`.

Separate NumPy/SciPy checks covered partitions, scores, intervals and decisions. For 740 classifier records including repeats, the maximum absolute training gradient component was 2.65 × 10⁻⁷. All 730 calibrations met the derivative tolerance of 10⁻⁸. The 20 slice-weighted checks use replayed memberships. See `docs/benchmarks.md`.

### 15.3 Navigating the evidence

|Question|Artifact inside the repository|
|:--|:--|
|Which choices came first?|`research/protocol.md`, `interventions.md`, `secondary.md`|
|Which examples were used?|`results/<study>/audit/seed-S.npz`|
|What was confirmed?|`results/<study>/audit/seed-S.json`|
|What was queried and predicted?|`results/<study>/acquisition/seed-S.npz`|
|What changed across variants?|`results/waterbirds/ablations/summary.json`|
|How sensitive are the contrasts?|`results/waterbirds/sensitivity.json`|
|Which comparison is conditional?|`results/clinc150/semantics.json`|
|Where are the chart inputs?|`results/figures/index.json` and `results/tables/`|
|What was reproduced?|`results/verification/` and `EXPERIMENT_LOG.md`|

Source images, utterances and encoder weights remain external to the release. The repository's software license does not confer rights to those materials.
