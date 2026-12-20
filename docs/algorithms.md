# Numerical contract

All math uses float64 after import. Let $n$ be rows, $d$ raw features, $q$ retained coordinates, $K$ slices, $C$ classes, $I$ iterations. The core accepts single-label classification only. A training, discovery, confirmation or calibration row must have a stable sample ID. The caller must also enforce identity across related records (patients, videos, augmentations). IDs alone cannot catch related observations.

## Geometry

`embeddings.unit_rows` maps $x$ to $x/\|x\|_2$ and keeps zero fixed. Predivide by the maximum absolute component to avoid overflow. Fit `PCA` on discovery after normalization. The centered matrix has thin SVD $X=USV^\top$. Since $X^\top X/(n-1)=V S^2 V^\top/(n-1)$, the first $q$ right singular vectors maximize projected variance under orthonormality. Use a positive largest-magnitude loading for each sign. Repeated singular values leave a non-unique basis. A held-out point uses the **same** training center and rotation. `Discoverer` caps axes at min(requested, n−1, d) and optionally bypasses PCA when dimensions is null. The display projection is separate.

Append $H(p)/\log C$ if configured, then center and divide every coordinate by its discovery population standard deviation (replace scales below $10^{-10}$ with one). This effectively whitens nonconstant retained PCA directions. Loss of rare low-variance information and amplification of small noise directions can both hurt discovery. Thin SVD costs $O(nd\min(n,d))$ time and $O(nd+\min(n,d)^2)$ memory, followed by $O(ndq)$ projection. Cache the transform, never refit it on confirmation or the pool.

## Mixture fit and transfer

For $z_i$ the transformed features and $e_i$ the binary discovery mistake, maximize

$$
J=\sum_i\log\sum_j\pi_j\,\mathcal N(z_i;\mu_j,\mathrm{diag}(v_j))\, [\theta_j^{e_i}(1-\theta_j)^{1-e_i}]^\lambda .
$$

At λ=0 this is ordinary diagonal mixture likelihood, at λ=1 a conditional-independence joint model. For other λ it is a weighted log-sum objective, without probabilistic calibration guarantees for the joint. A model that perfectly separates error labels during fitting may be useless at transfer.

1. Seed one center uniformly, each additional center with probability proportional to the nearest squared distance, then alternate nearest-center assignments and means (Lloyd's squared-error objective). If all distances vanish, take the next unused row. Reseed empty centers from farthest examples. Initialize hard responsibilities. The errors-only baseline learns centers from discovery mistakes, falling back to all rows with an explicit diagnostic when fewer than K mistakes exist. Random grouping is a seeded hash of the raw vector, stable under batching.
2. For each component compute $a_{ij}=\log\pi_j-\tfrac12\sum_l[\log(2\pi v_{jl})+(z_{il}-\mu_{jl})^2/v_{jl}]+\lambda[e_i\log\theta_j+(1-e_i)\log(1-\theta_j)]$. With $m_i=\max_j a_{ij}$, use $m_i+\log\sum_j\exp(a_{ij}-m_i)$ for the objective. For a subnormal diagonal variance, first divide residuals by the standard deviation so the reciprocal variance need never be represented. A log score outside float64 range raises an error. Normalize shifted exponentials for responsibilities $r_{ij}$.
3. Jensen's inequality gives the lower bound $\sum_{ij}r_{ij}(a_{ij}-\log r_{ij})$ for row-stochastic $r$. The E-step attains equality. With $N_j=\sum_i r_{ij}$, a Lagrange multiplier on the simplex gives $\pi_j=N_j/n$. Setting first derivatives to zero gives the responsibility-weighted mean, average squared residual about that mean, and average binary error. Project variances onto $[v_{\min},\infty)$ and Bernoulli rates onto $[10^{-6},1-10^{-6}]$. These are coordinate-wise constrained optima. Compute centered residuals instead of subtracting large second moments. Below mass $10^{-12}$ retain the last mean and variance, set the rate to 1/2, floor mass and renormalize. This exceptional intervention need not be monotone.
4. Stop when the absolute change in **mean** objective is at most `tol` or `max_iter` is reached. Log the trace and convergence status. A local optimum, correlated features or near-identical components can split or merge concepts arbitrarily.
5. To assign any row remove the entire error term, normalize prior times Gaussian density, and use its maximum for the tested partition. The powered channel is deliberately omitted at inference. Soft weights remain available for ranking. A seed fixes initialization, not component numbering across fits.

Lloyd and EM each cost $O(InKq)$ time with $O(nq+nK+Kq)$ working storage. The implementation loops over components and vectorizes rows to avoid a rank-three difference tensor. One-hot baseline membership uses the nearest center.

## Probability and calibration

`uncertainty` returns entropy $-\sum_c p_c\log p_c$ in nats, maximum probability and the largest minus second-largest probability. Higher uncertainty is neither necessary nor sufficient for error. `metrics` averages correctness, $-\log p_y$ (floor at float64's smallest positive normal) and $\sum_c(p_c-1[c=y])^2$ over rows. Binary Brier in this convention is twice the one-column convention. Confidence bins are left-closed equal-width intervals except the final upper endpoint is included. Empty bins have no accuracy. Top-label ECE is $\sum_b(n_b/n)|\bar p_b-\bar a_b|$. It depends on binning and can hide class-specific failures.

For logits $z$ optimize calibration NLL over inverse temperature $\beta=1/T\in[.01,100]$. Its derivative is the mean of $\sum_c p_c(\beta) z_c-z_y$, and second derivative is mean softmax-weighted logit variance, nonnegative. Choose a boundary if the derivative never crosses zero, otherwise bisect 55 times. An already stationary solution uses T=1. Positive scaling preserves within-row ranking. With probabilities alone use log probabilities up to a row constant and the same finite floor. Scores cost $O(nC)$ time and memory, scaling $O(InC)$ time. A global scalar cannot undo distribution shift.

Floating-point ties need care because changing the predicted class changes the error indicator. The decision is the first maximum in input class order. When a monotone transform rounds a smaller value up to a tie and changes that decision, the implementation lowers only the spuriously tied values by one representable step. Actual ties stay tied. Rows with large common offsets are centered before scaling to preserve logit differences. Calibration can change confidence and uncertainty without changing which observations were classified correctly.

## Confirmation

Fix every assignment rule before looking at confirmation labels. For $N$ held-out rows, $E$ errors overall and $a$ errors in a slice of size $n$, test for elevated error against the disjoint complement. Under exchangeability conditional on margins the upper tail is
$$
p=\sum_{h\ge a}\binom{E}{h}\binom{N-E}{n-h}/\binom{N}{n}.
$$
Use the hypergeometric survival function. If either arm has fewer than the configured minimum, set the decision p-value to one and report insufficient evidence. Order all K p-values, return $\min(1,\max_{i\le j}(K-i+1)p_{(i)})$ at rank $j$ starting at one. Require positive empirical excess and adjusted p ≤ α. Holm controls familywise error within this one family by sequential Bonferroni, without independence between tests. This does not permit searching across repeated audits for the best adjusted p-value.

Report the whole-cohort error separately. Confidence intervals are **marginal**, not simultaneous. The Wilson interval inverts $(\hat p-p)^2\le z_{.975}^2p(1-p)/n$. For the excess, resample within each arm. Resampled binary counts are exactly binomial with empirical probabilities, avoiding row-level resampling. The 2.5th and 97.5th percentiles of the differences give a descriptive interval. Constant arms, small counts, conditioning on a selected slice, and correlated rows limit interpretation. Bootstrap intervals do not decide confirmation. Empty arms have undefined rates or contrasts represented by null. Runtime is $O(N+K\log K+KR)$ plus K exact tails for R resamples, extra space $O(N+K+R)$. Dependencies within households, subjects or time series require a different design.

## Label acquisition

`active_learning.acquire` has no target or subgroup-annotation arguments. Given the frozen K-column membership matrix, each confirmed slice gets a severity
$$
s_j=\max(0,\hat e_j-\hat e_{-j})\,n_j/(n_j+20).
$$
Others receive zero. This heuristic reliability discount is not a posterior or a probability of significance. Put $F_i=\sum_j r_{ij}s_j$. For unit features, let $D(i,S)=\tfrac12\min_{a\in S}\|x_i-x_a\|_2$, or one if the set is empty. For selected indices S and existing training anchors A, choose the remaining maximizer of
$$
0.35H(p_i)/\log C+0.40F_i+0.15 D(i,S)+0.10 D(i,A).
$$
Weights are fixed hypotheses. Distances use the audited feature space. Coverage can favor outliers, severity can fail under transfer and confirmed error need not be learnable. A missing anchor set makes coverage constant. The hybrid drops the failure term. Core-set maximizes distance to the union of anchors and selections. Diversity alone uses selected points only. Both are greedy approximations and make no downstream guarantee.

Entropy and margin rank once, $O(nC+n\log n)$ time. Random uses a seeded permutation. Geometry updates use running minima, $O(nd(b+|A|))$ time for budget b, $O(nd+nK+nC)$ storage plus a bounded distance block. For BADGE let $h_i=p_i-\mathrm{onehot}(\arg\max p_i)$. The squared distance between $h_i x_i^\top$ and $h_j x_j^\top$ is
$\|h_i\|^2\|x_i\|^2+\|h_j\|^2\|x_j\|^2-2(h_i^\top h_j)(x_i^\top x_j)$.
This implements D² seeding in $O(bn(d+C))$ time and $O(n(d+C))$ storage. Start with largest norm. Sample unused points uniformly if all distances vanish.

## Refitting a frozen representation

For $Z=XW+\mathbf1b^\top$ minimize $\sum_i a_i[-Z_{iy_i}+\log\sum_c\exp Z_{ic}]+\lambda\|W\|_F^2/2$, where weights are nonnegative and normalized to sum one. The residual is $R_{ic}=a_i(p_{ic}-1[c=y_i])$. The weight gradient is $X^\top R+\lambda W$ and the intercept gradient sums residuals by column. Every class needs positive mass. The objective is convex with a redundant common intercept. A free intercept is why the regularizer alone cannot resolve missing classes. The NumPy objective and gradients feed SciPy L-BFGS-B without bounds. Cost per evaluation is $O(ndC)$ and working storage $O(nd+nC+mdC)$ for m retained quasi-Newton steps.

Uniform ERM, inverse frequency $n/(C n_y)$ and slice weighting $1+3F_i$ share the solver. A warm start plus a separate validation set enables early stopping with a best-iterate checkpoint. Targeting a frozen head leaves the encoder unchanged. Inspect average accuracy and each group, since reweighting can trade one for another. A probability or cluster score from a bad representation cannot supply missing causal or subgroup labels.
