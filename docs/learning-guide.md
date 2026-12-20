# Learning Blindspot by reconstructing it

You know basic Python and probability. The next step is to connect a parameter you can derive, a line you can debug and a claim you can defend. Keep a scratch notebook. For every section below, predict the output, run the example and change one input. Each Python block is self-contained after installing the core package. `python -m pytest -q tests/test_guide.py` checks the examples.

## How to use this guide

1. **Build a representation.** Work through 1–2, then extract one real activation with the [adapter examples](../examples/torch_features.py).
2. **Fit a probability model.** In 3–9, calculate at least one update on paper. Rebuild a two-component version before reading the library's optimizations.
3. **Decide what counts as evidence.** Work through 10–15, then inspect the seed-11 audit. Recalculate the result for component 3.
4. **Intervene.** Use 16–20 to implement a policy, measure its cost and explain why its result could be negative. Read the [report](../research/report.md) after forming a prediction.

Throughout, a row is an example, $n$ is the number of rows, $d$ the feature width, $C$ the class count and $K$ the number of candidate groups. A **slice** is a rule selecting a subgroup. A **component** is one part of a fitted mixture. A **group** in the benchmark is a recorded evaluation attribute, withheld from discovery and acquisition. The same word “group” in an API response can mean a component ID, so check the generating function.

## 1. Neural network representations

**Intuition.** A network turns an input into a sequence of descriptions. Early vision layers may emphasize edges. Later layers combine patterns. The final head compresses a rich description into one score per class. Two inputs can receive the same prediction while depending on very different patterns. A vector before the head can preserve clues that the class score lost.

**Math.** For a row vector $x$, a hidden layer produces $h=\max(0,xW+b)$ coordinate by coordinate. A linear head gives logits $z=hV+c$. Softmax turns these into $p_j=\exp(z_j)/\sum_l\exp(z_l)$. In code subtract the maximum first. The common factor cancels. The true label enters the loss $-\log p_y$ only after prediction.

**Worked example.** With $x=(1,-1)$ and the matrices below, $xW=(2,-1)$, $h=(2,0)$ and $z=(2,-2)$. Class 0 gets probability 0.9820. If the label is 1, the loss is about 4.018. A confident answer can carry large loss.

```python
import numpy as np
from blindspot import Batch

x = np.array([[1., -1.]])
h = np.maximum(0, x @ np.array([[1., 0.], [-1., 1.]]))
z = h @ np.array([[1., -1.], [0., 1.]])
b = Batch(["image-1"], h, logits=z, labels=[1])
assert b.predictions[0] == 0 and b.errors[0]
np.testing.assert_allclose(b.losses, [4.018149928], rtol=1e-7)
```

**In Blindspot.** Read [`TorchAdapter.extract`](../src/blindspot/adapters.py) and [`Batch.losses`](../src/blindspot/core.py). A forward hook observes a layer without editing its architecture. The model runs in evaluation mode for extraction. State and hooks must be restored even if prediction fails. A spatial feature map can be averaged over spatial dimensions to produce one vector per row.

**Common mistakes.** Applying softmax twice changes probabilities. Reading a model in training mode can make dropout stochastic or update batch statistics. Extracting a tensor after an in-place operation can change what you thought you saved.

**Exercises.** Change the label to zero and compute the new loss. Construct two different hidden vectors with identical logits under a rank-deficient head. Explain what diagnostic information survives in each representation.

**Interview.** Where would you hook a ResNet and why? A strong answer names the layer, gives its shape, states what pooling discards and proposes a held-out comparison with logits.

## 2. Embedding spaces

**Intuition.** An embedding is a point. A distance measures a particular notion of similarity, sometimes the wrong one. If doubling every intensity doubles a vector, a model that cares about shape may benefit from comparing directions. If length encodes signal quality, that same normalization can hide useful information.

**Math.** Put $u=x/\|x\|_2$ for a nonzero row. Then $u^\top v=\cos\alpha$ for two unit vectors and $\|u-v\|^2=2-2u^\top v$. Distance divided by two lies in $[0,1]$. Zero has no direction. Blindspot keeps it at zero, so the identity with two unit norms does not apply to it.

**Worked example.** Rows $(3,4)$ and $(6,8)$ are five units apart but normalize to the same point. A row $(-3,-4)$ is the opposite direction. Its normalized distance from $(3,4)$ is two. Computing $x^2$ naively can overflow even when the normalized answer exists.

```python
import numpy as np
from blindspot.embeddings import unit_rows

u = unit_rows([[3., 4.], [6., 8.], [-3., -4.], [0., 0.],
               [3e200, 4e200]])
np.testing.assert_allclose(u[0], [.6, .8])
np.testing.assert_allclose(u[[1, 4]], [u[0], u[0]])
np.testing.assert_allclose(np.linalg.norm(u[0] - u[2]), 2.)
assert not u[3].any()
```

**In Blindspot.** [`unit_rows`](../src/blindspot/embeddings.py) first divides by each row's largest absolute entry and works in bounded blocks. [`nearest`](../src/blindspot/active_learning.py) compares normalized points to initial training anchors. Waterbirds ranking always uses the audited ResNet features, even when the discovery ablation uses OpenCLIP features.

**Common mistakes.** Do not compare embeddings from different encoders in the same coordinate system merely because their widths match. A cluster on a two-dimensional plot can be a projection artifact. An embedding can encode sensitive proxies.

**Exercises.** Derive the distance identity by expanding the dot product. Construct two points whose ordering reverses when switching from raw distance to cosine similarity. Explain the role of a zero vector.

**Interview.** Why freeze the backbone? It isolates the head and acquisition intervention, amortizes the expensive pass and also limits which mistakes can be fixed.

## 3. Gaussian distributions

**Intuition.** A Gaussian gives high density to points near its center relative to its spread. A difference of one unit is surprising if the standard deviation is 0.1 and ordinary if it is 10. A density is a height. To obtain probability for continuous observations, integrate over a region.

**Math.** For mean $\mu$, variance $v>0$ and one coordinate $x$,

$$
\log p(x)=-\tfrac12[\log(2\pi v)+(x-\mu)^2/v].
$$

For a diagonal covariance, add the terms over coordinates. The squared distance term penalizes departure from the center. The normalization term penalizes making the component excessively broad. Omitting it biases assignment toward broad clusters.

**Worked example.** With mean zero and variance one, the log density at zero is about −0.91894. At two it is smaller by $2^2/2=2$. The ratio of densities is $e^{-2}\approx0.1353$. With variance 0.01 the density at its center exceeds one. That is valid.

```python
import numpy as np
from blindspot.mixture import gaussian_log_pdf

scores = gaussian_log_pdf([[0.], [2.]], [[0.]], [[1.]])[:, 0]
np.testing.assert_allclose(scores, [-.9189385332, -2.9189385332])
assert np.isclose(np.exp(scores[1] - scores[0]), np.exp(-2))
assert np.exp(gaussian_log_pdf([[0.]], [[0.]], [[.01]])[0, 0]) > 1
```

**In Blindspot.** Study [`gaussian_log_pdf`](../src/blindspot/mixture.py). It loops over components and reduces across features with `einsum`, keeping an $n\times K$ output. Compare its result to SciPy in [the density test](../tests/test_discovery.py).

**Common mistakes.** Passing standard deviations where variances are expected silently rescales distances. Multiplying hundreds of tiny probabilities underflows. Zero variance makes the formula undefined.

**Exercises.** Compute the log density of $(1,2)$ for a zero-mean normal with diagonal $(1,4)$. Explain which term changes if only the second variance doubles.

**Interview.** Can a density above one be meaningful? Explain probability mass as an integral and show the 0.1 standard deviation example.

## 4. Maximum likelihood estimation

**Intuition.** Imagine the data is fixed on your desk. A likelihood compares candidate parameter values by how much probability or density each would give that data. Multiplying independent observations is easier in log space. The resulting sum gives the same optimizer because the logarithm is increasing.

**Math.** If $m$ of $n$ rows are errors and the error rate is $\theta$, the Bernoulli log likelihood is $m\log\theta+(n-m)\log(1-\theta)$. Differentiating yields $m/\theta-(n-m)/(1-\theta)=0$. The interior solution is $\hat\theta=m/n$. The second derivative is negative. At $m=0$ or $m=n$ the unconstrained optimum is a boundary. With fractional observation weights, replace counts by weighted sums.

**Worked example.** One mistake in four gives $\hat\theta=0.25$. The likelihood of that specific ordered sequence is $0.25(0.75)^3=0.10546875$. A 50% error model assigns $0.5^4=0.0625$. If the mistaken row has weight three and the correct rows each have weight one, the weighted estimate is 0.5.

```python
import numpy as np

e = np.array([1., 0., 0., 0.])
def ll(t):
    return (e * np.log(t) + (1 - e) * np.log1p(-t)).sum()
assert np.isclose(np.exp(ll(.25)), .10546875)
assert ll(.25) > ll(.5)
assert np.average(e, weights=[3., 1., 1., 1.]) == .5
```

**In Blindspot.** [`DiagonalGMM._maximize`](../src/blindspot/mixture.py) uses fractional membership as weight. [`training.objective`](../src/blindspot/training.py) adds a penalty to the classification loss, making that estimate regularized. The auxiliary objective with a general error power is a weighted criterion and does not have the same interpretation as a normalized joint likelihood.

**Common mistakes.** Likelihood as a function of $\theta$ is not a posterior distribution. Selecting a group because its fitted error is large biases the same-data estimate. Maximization also assumes a family that may be misspecified.

**Exercises.** Differentiate the weighted log likelihood. Investigate the all-correct case with and without a probability floor. Find the one-dimensional Gaussian MLE of variance when the mean is unknown.

**Interview.** Why divide by $n$ for Gaussian MLE and $n-1$ for the usual unbiased sample variance? They optimize different criteria. Estimating the mean consumes a degree of freedom.

## 5. Gaussian mixture models

**Intuition.** One bell curve cannot express two distinct peaks. A mixture combines several densities with nonnegative weights summing to one. Each observation can be plausible under several components, which matters when a label queue is prioritized by a weighted average.

**Math.** Let $\phi_j(x)$ be component $j$'s Gaussian density. The mixture is $p(x)=\sum_j\pi_j\phi_j(x)$. Bayes' rule gives membership $r_j(x)=\pi_j\phi_j(x)/p(x)$. With equal weights and common spherical covariance, hard membership is nearest center. Unequal weights and variances move the boundary.

**Worked example.** Two unit-variance components have centers −1 and 1, priors 0.7 and 0.3. At zero the densities match and the first membership is 0.7. At one the second membership is $0.3/(0.3+0.7e^{-2})\approx0.760$. Log-space normalization avoids dividing separate values that have both underflowed.

```python
import numpy as np
from blindspot.mixture import gaussian_log_pdf, logsumexp_rows

scores = gaussian_log_pdf([[0.], [1.]], [[-1.], [1.]], [[1.], [1.]])
scores += np.log([.7, .3])
r = np.exp(scores - logsumexp_rows(scores)[:, None])
np.testing.assert_allclose(r[0], [.7, .3])
assert np.isclose(r[1, 1], .3 / (.3 + .7 * np.exp(-2)))
np.testing.assert_allclose(r.sum(axis=1), 1.)
```

**In Blindspot.** Compare [`DiagonalGMM.posterior` and `kmeans`](../src/blindspot/mixture.py). Discovered regions are tested using hard assignments. Within the pool, a row with 60% and 40% membership can receive partial severity from both. This is deliberately a proxy, since the measured error rates are for hard groups.

**Common mistakes.** A large posterior means relative fit among supplied components. A point far from all components can still have a posterior close to one. A mixture component is not automatically an interpretable human category.

**Exercises.** Solve the equal-posterior boundary for these priors. Change one variance and see whether the regions remain separated by one cut. Compare posterior confidence with absolute log density.

**Interview.** What does a GMM buy over k-means? Discuss uncertainty, priors and scale, then give the costs of extra parameters, numerical instability and local optima.

## 6. Latent variables

**Intuition.** You observe features and, for audit examples, whether the classifier erred. You never directly observe the component that might have generated them. That missing component is a latent variable. Its inferred identity can differ from any known real-world group.

**Math.** Write $Z_i\in\{1,\ldots,K\}$ for the unknown component. At error power one the factorization is $p(v,e,Z=j)=\pi_j\phi_j(v)\theta_j^e(1-\theta_j)^{1-e}$. This assumes the feature vector and mistake are independent conditional on the component. At power two the Bernoulli likelihood is squared. Summing the squared probabilities over $e$ yields $\theta_j^2+(1-\theta_j)^2$, generally different from one.

**Worked example.** At a point where both prior-weighted densities match, take error rates 0.8 and 0.2. A known mistake puts weight 0.8 on the first component at power one and $0.64/0.68=0.9412$ at power two. At deployment the mistake indicator is unavailable. Feature-only membership is 0.5 for each.

```python
import numpy as np

observables = np.array([.5, .5])
rate = np.array([.8, .2])
def fit_weights(power):
    w = observables * rate**power
    return w / w.sum()
np.testing.assert_allclose(fit_weights(1), [.8, .2])
np.testing.assert_allclose(fit_weights(2), [16/17, 1/17])
np.testing.assert_allclose(observables / observables.sum(), [.5, .5])
assert not np.isclose(.8**2 + .2**2, 1)
```

**In Blindspot.** [`Discoverer.fit` and `membership`](../src/blindspot/discovery.py) intentionally have different inputs. The latter uses the Gaussian factors and observable predictive entropy. Calling this exact marginalization of an arbitrary powered joint model would be incorrect. It is a chosen transfer rule.

**Common mistakes.** Letting the held-out error bit determine membership mechanically creates high-error groups. Component numbers can permute across fits without changing the density. Never match two runs by component number alone.

**Exercises.** Repeat the calculation for a correct example. Choose rates 0.8 and 0.5 to see why summing the powered channel may distort even the prior. Explain how to compare two partitions via sample IDs.

**Interview.** If error labels separate perfectly during training, will transfer work? Only when observable features distinguish the components on new rows. A label-permutation and transfer test can expose dependence on forbidden information.

## 7. Expectation-maximization

**Intuition.** If you knew each assignment, computing a component mean would be easy. If you knew each component mean and spread, computing soft assignments would be easy. EM alternates these operations. Its guarantee concerns a fitting objective. Component usefulness is a separate empirical question.

**Math.** Let $a_{ij}$ be the log of each positive summand for row $i$. Introduce nonnegative weights $q_{ij}$ summing to one per row. Jensen gives

$$
\log\sum_j\exp(a_{ij})=\log\sum_j q_{ij}\frac{\exp(a_{ij})}{q_{ij}}
\ge \sum_j q_{ij}(a_{ij}-\log q_{ij}).
$$

The E-step sets $q$ to the row softmax of $a$. The ratio inside the sum is then constant, giving equality. The M-step increases the bound at fixed $q$. With $N_j=\sum_iq_{ij}$, the updated weight is $N_j/n$ by a Lagrange multiplier. Differentiating the Gaussian terms gives the weighted mean and the weighted average squared residual about the new mean. The Bernoulli rate is the weighted fraction of mistakes for a positive power. The power cancels from that isolated derivative but changes $q$.

**Worked example.** Observations −1 and 1, equal priors, initial means −1 and 1, unit variances. Row −1 assigns $1/(1+e^{-2})=0.8808$ to the first component. The updated first mean is −0.7616. Both new variances are about 0.4200. The following code executes one exact update manually.

```python
import numpy as np
from blindspot.mixture import gaussian_log_pdf

x = np.array([[-1.], [1.]])
scores = gaussian_log_pdf(x, x, np.ones((2, 1))) + np.log(.5)
q = np.exp(scores - scores.max(1, keepdims=True))
q /= q.sum(1, keepdims=True)
mass = q.sum(0)
means = (q.T @ x).ravel() / mass
var = (q * (x - means)**2).sum(0) / mass
np.testing.assert_allclose(means, [-.761594156, .761594156])
np.testing.assert_allclose(var, [.41997434, .41997434])
```

**In Blindspot.** Trace [`_expect`, `_maximize` and `fit`](../src/blindspot/mixture.py). Recompute the objective after the update and check absolute change in the **mean** per row. Exact EM steps are monotone up to rounding. Reinitialization or negligible-mass safeguards can break the proof.

**Common mistakes.** Using the old mean to update variance gives a different step. Mixing hard and soft assignments breaks the derivation. A small objective change can indicate a local plateau. Reaching the iteration cap is distinct from convergence.

**Exercises.** Derive the variance update by differentiating with respect to $v$ directly. Repeat the worked step with priors 0.8 and 0.2. Plot objective traces from the original 100-step and extended 500-step studies for seed 73.

**Interview.** Explain why the E-step closes the bound gap. Draw an inequality chain from the old objective to the new objective. State why this cannot certify a global optimum.

## 8. Covariance matrices

**Intuition.** Variance measures spread in one direction. Covariance measures how coordinates move together. A tilted cloud can have identical coordinate variances to a roughly round cloud. Off-diagonal entries reveal the tilt.

**Math.** A covariance matrix is $\Sigma=E[(X-\mu)(X-\mu)^\top]$. Every quadratic form $a^\top\Sigma a=\mathrm{Var}(a^\top X)$ is nonnegative. A full Gaussian uses a log determinant and a Mahalanobis distance. Diagonal structure reduces $d(d+1)/2$ free covariance terms per component to $d$. It excludes within-component rotation. For a diagonal likelihood with independent lower bounds $v_h\ge\epsilon$, clipping the unconstrained variance at $\epsilon$ is the constrained optimum.

**Worked example.** For $(1,1),(2,2),(3,3)$, center at $(2,2)$. The sample covariance divides by two and has every entry one. Its eigenvalues are zero and two. The data vary along the diagonal only. Fitting a full Gaussian without regularization would require an inverse that does not exist.

```python
import numpy as np
from blindspot.mixture import DiagonalGMM

x = np.array([[1., 1.], [2., 2.], [3., 3.]])
cov = np.cov(x, rowvar=False)
np.testing.assert_allclose(np.linalg.eigvalsh(cov), [0., 2.], atol=1e-12)
fit = DiagonalGMM(2, variance_floor=.01).fit(np.ones((20, 2)))
assert (fit.variances_ >= .01).all()
assert np.isfinite(fit.posterior([[1., 1.]])).all()
```

**In Blindspot.** [`_maximize`](../src/blindspot/mixture.py) centers before squaring. Subtracting $E[X]^2$ from $E[X^2]$ at large offsets can lose the entire small variance through cancellation. A collapse onto a single point can otherwise send the likelihood toward infinity. The benchmark checks floors of 0.0001, 0.001 and 0.01.

**Common mistakes.** Confusing variance clipping with adding a constant to every variance changes the estimator. Global PCA decorrelation need not diagonalize every local component. Correlation alone does not identify a cause.

**Exercises.** Replace the last point with $(3,2)$ and calculate both eigenvalues. Compare covariance parameter counts at width 512 and 12. Name a sample-size regime in which a full model is poorly identified.

**Interview.** How would you implement full covariance safely? Discuss a positive-definite constraint, Cholesky factorization, triangular solves, log diagonals and small-group sample sizes.

## 9. Principal component analysis

**Intuition.** PCA finds a line through the centered point cloud that captures the greatest variance, then perpendicular directions capturing the remaining variance. This reduces fitting cost and improves conditioning when features are redundant. Low-variance directions may still identify rare mistakes.

**Math.** For centered rows in $X$, maximize $\|Xv\|^2$ subject to $\|v\|=1$. The stationary condition $X^\top Xv=\gamma v$ makes the solution a leading eigenvector. Thin SVD gives $X=USV^\top$ and the eigenvalues of the sample covariance are $s_i^2/(n-1)$. Future data use the fixed discovery mean, then multiply by the retained columns of $V$.

**Worked example.** For $(1,1),(2,2),(3,3)$, the leading unit axis is $(1,1)/\sqrt2$ up to sign. Its explained sample variance is two. The row $(4,4)$ is two units from the mean on each coordinate and projects to $2\sqrt2$. Subtracting the new batch's own mean would instead give zero for that single row.

```python
import numpy as np
from blindspot.embeddings import PCA

x = np.array([[1., 1.], [2., 2.], [3., 3.]])
pca = PCA(1).fit(x)
np.testing.assert_allclose(pca.explained_variance_, [2.])
np.testing.assert_allclose(abs(pca.transform([[4., 4.]])), [[2*np.sqrt(2)]])
reconstructed = pca.transform(x) @ pca.components_ + pca.mean_
np.testing.assert_allclose(reconstructed, x)
```

**In Blindspot.** [`PCA.fit`](../src/blindspot/embeddings.py) fixes sign by the largest absolute loading. [`Discoverer._prepare`](../src/blindspot/discovery.py) first normalizes input rows and later divides nonconstant retained scores by discovery population standard deviations. The worked example demonstrates PCA alone. Scaling scores after projection changes distance geometry.

**Common mistakes.** Computing axes on all examples leaks evaluation geometry. Eigenvectors can flip signs or rotate in tied subspaces without changing the projection. Compare subspaces or reconstruction errors, alongside explained variance.

**Exercises.** Add a small orthogonal perturbation and quantify reconstruction loss. Repeat with a class label that depends only on the perturbation. Explain the discrepancy between reconstruction and classification.

**Interview.** Why use SVD? It avoids explicitly forming a potentially huge covariance and squaring the condition number. For very large data, discuss a two-pass or randomized approach and how you would validate it.

## 10. Model uncertainty

**Intuition.** A probability vector describes what the predictor believes given its inputs and training history. A mistaken shortcut can make it certain for the wrong reason. For any specific row we observe error only after receiving a trustworthy label.

**Math.** Top confidence is $\max_c p_c$. Margin is the gap between the two largest probabilities. Entropy $H=-\sum_c p_c\log p_c$ measures dispersion in nats, with $0\log0=0$. Divide by $\log C$ for a unit range. In a binary task smaller margin and greater entropy give the same ordering. For three or more classes the remaining probability mass matters. Negative log likelihood $-\log p_y$ penalizes confident mistakes strongly. Our multiclass Brier score is the sum of squared probability residuals across classes, averaged across observations.

**Worked example.** Two rows both have probabilities $(0.9,0.1)$. One is correct, one wrong. Both have entropy 0.3251 and margin 0.8. Their losses differ by $\log9$. The average Brier is $(0.02+1.62)/2=0.82$.

```python
import numpy as np
from blindspot.uncertainty import uncertainty, metrics

p = np.array([[.9, .1], [.9, .1]])
u = uncertainty(p)
np.testing.assert_allclose(u["entropy"], [.3250829734] * 2)
np.testing.assert_allclose(u["margin"], [.8, .8])
m = metrics(p, [0, 1])
assert np.isclose(m["brier"], .82) and m["accuracy"] == .5
assert np.isclose(m["nll"], -np.log(.09) / 2)
```

**In Blindspot.** [`uncertainty` and `metrics`](../src/blindspot/uncertainty.py) separate label-free quantities from label-dependent scoring. Compare the Waterbirds and CLINC150 rows for entropy and margin in [the policy table](../results/tables/policies.csv).

**Common mistakes.** A single entropy score cannot separately identify irreducible ambiguity and model uncertainty. Always specify natural or base-two logarithms and the Brier convention. Never rank the unlabeled pool by true loss.

**Exercises.** Find two three-way distributions with the same margin but different entropy. Construct a case in which the least-confident ordering disagrees with margin. Explain why calibration can change the queue.

**Interview.** What failure does entropy sampling miss? Give a concrete confidently wrong region, then explain why an independently validated group score could help and when transfer could fail.

## 11. Probability calibration

**Intuition.** Among many predictions given 80% confidence, roughly 80% should be right. This is a statement about a population. Even a perfectly calibrated model can make mistakes. A classifier that always outputs the class proportions can be calibrated yet useless for ranking.

**Math.** Top-label expected calibration error (ECE) partitions confidence into bins and sums $(n_b/n)|\mathrm{accuracy}_b-\mathrm{confidence}_b|$. The statistic depends on bin edges. Temperature scaling divides logits by $T>0$ before softmax. Let $\beta=1/T$. Per-example negative log likelihood is $\log\sum_c e^{\beta z_c}-\beta z_y$. Its slope is $\sum_c p_c z_c-z_y$ and its curvature is the probability-weighted variance of the logits. Thus the aggregate slope is monotone and a sign change brackets a minimum.

**Worked example.** Four identical forecasts favor class 0 with odds 9 to 1. Three labels are 0 and one is 1. ECE is $0.90-0.75=0.15$. The best constant probability on these four rows is 0.75, or odds 3 to 1. Since $\log(9)/2=\log(3)$, the fitted temperature is two. All four hard predictions stay fixed.

```python
import numpy as np
from blindspot.uncertainty import apply_temperature, calibrate, metrics

z = np.tile([np.log(9.), 0.], (4, 1))
y = [0, 0, 0, 1]
t = calibrate(z, y)
assert np.isclose(t, 2.)
assert np.isclose(metrics(apply_temperature(z, 1.), y)["ece"], .15)
assert metrics(apply_temperature(z, t), y)["ece"] < 1e-10
```

**In Blindspot.** [`calibrate` and `reliability`](../src/blindspot/uncertainty.py) put probability one in the final bin and leave empty bin accuracy undefined. The example measures fit on calibration rows to illustrate the optimizer. In a real evaluation score different rows. On Waterbirds, mean test ECE rose from 0.0129 to 0.0165 despite the calibration fit.

**Common mistakes.** Fitting and reporting on the same examples produces optimistic calibration results. ECE can be small when opposite errors cancel inside one bin. Positive temperature preserves the within-row class order, yet multiclass uncertainty rankings across rows can change.

**Exercises.** Recalculate the example when two labels are 0. Locate the solution under the bounded inverse-temperature interval. Create two equally large subgroups with opposite calibration errors and zero aggregate gap.

**Interview.** Why optimize log loss instead of ECE? Explain the smooth convex objective in inverse temperature, proper probability scoring and bin sensitivity.

## 12. Statistical hypothesis testing

**Intuition.** You inspected many patterns and noticed a cluster of errors. Reuse of those same examples to claim independent evidence would reward the search. First freeze the rule that assigns new inputs. Then count errors in a disjoint confirmation batch.

**Math.** Suppose a frozen component contains $n$ of $N$ confirmation observations and $a$ of $E$ total mistakes. If errors are exchangeable with respect to the group under the null, all $n$-row subsets are equally plausible conditional on the margins. The probability of at least $a$ errors is

$$
\sum_{h=a}^{\min(n,E)}\binom{E}{h}\binom{N-E}{n-h}\big/\binom{N}{n}.
$$

This is the one-sided Fisher exact tail for increased error. Its inputs are counts for the subgroup and its disjoint complement. The false-positive rate of a repeated testing process and the chance a particular claim is false are different quantities.

**Worked example.** Seed 11, component 3 in the raw audit, has 30 errors and 35 successes. The remaining 435 have 52 errors and 383 successes. Error excess is $30/65-52/435=0.3420$. The one-sided tail is approximately $7.62\times10^{-10}$.

```python
import numpy as np
from scipy.stats import fisher_exact, hypergeom
from blindspot.statistics import wilson

p = fisher_exact([[30, 35], [52, 383]], alternative="greater").pvalue
np.testing.assert_allclose(p, hypergeom.sf(29, 500, 82, 65), rtol=1e-10)
assert abs(p - 7.6167135217e-10) < 1e-18
lo, hi = wilson(30, 65)
assert .345 < lo < .347 and .581 < hi < .582
```

**In Blindspot.** [`statistics.validate`](../src/blindspot/statistics.py) checks both arm sizes, reports the effect and runs multiple-comparison correction. The complement is 11.95% error. The whole confirmation set is 16.4% error and includes the slice. They answer different comparison questions. [`check_disjoint`](../src/blindspot/core.py) catches repeated IDs, while you must handle correlated or duplicated underlying subjects.

**Common mistakes.** Choosing the tail after seeing a direction, optimizing $K$ on confirmation, or randomly splitting frames of the same video can invalidate the test. A small p-value need not imply a large, stable or fixable effect.

**Exercises.** Explain why the survival function argument is 29. Repeat with one error out of two, and identify the support decision. Design a split for repeated users with multiple sessions.

**Interview.** What would you do after seeing an unsupported but alarming slice? Freeze it, record the uncertainty and seek enough independent observations under an appropriate sampling plan.

## 13. Bootstrap confidence intervals

**Intuition.** If you could repeat sampling, your measured gap would change. The bootstrap approximates that variation by sampling the observed rows with replacement. The unit being resampled defines what kind of variation you study.

**Math.** In an arm with $a$ errors in $n$ independent binary observations, resampling $n$ rows yields an error count $A^*\sim\mathrm{Binomial}(n,a/n)$. Independently resample the complement. Store $A^*/n-B^*/m$. Percentiles 2.5 and 97.5 give a nominal 95% percentile interval. A different tool, Wilson's interval, inverts $(\hat p-p)^2\le z^2p(1-p)/n$ for one proportion. It can express uncertainty even after zero observed mistakes.

**Worked example.** For the previous 30/65 versus 52/435, the stored 2,000-draw interval is approximately [0.2143, 0.4612]. The seed is the study seed plus component index. With ten correct predictions out of ten, every bootstrap error proportion is zero, whereas the Wilson upper endpoint is about 0.278.

```python
import numpy as np
from blindspot.statistics import bootstrap_difference, wilson

interval = bootstrap_difference(30, 65, 52, 435, seed=11 + 3, resamples=2000)
np.testing.assert_allclose(interval, [.2143191866, .4611847922], atol=1e-8)
assert bootstrap_difference(0, 10, 0, 10) == (0., 0.)
assert .277 < wilson(0, 10)[1] < .278
```

**In Blindspot.** Compare [`bootstrap_difference`](../src/blindspot/statistics.py) with [`benchmarks.sensitivity.bootstrap`](../benchmarks/sensitivity.py). The latter resamples test images within recorded groups. Every policy and every seed keeps the same multiplicity for each image. It recomputes the minimum after resampling. The primary Student intervals instead use paired differences over randomizations.

**Common mistakes.** Sampling predictions as independent rows when several refer to the same image discards pairing. Bootstrap intervals can have poor coverage for extreme rates, tiny groups and nonsmooth statistics. Selection can make marginal intervals misleading. An empirical 95% interval does not give a 95% posterior probability.

**Exercises.** Replace the binomial shortcut with explicit sampled indices. Compare quantiles over many seeds. Design a cluster bootstrap when several images come from one patient.

**Interview.** What uncertainty is absent from the ten-seed interval? Explain that test identities are held fixed, then describe a paired image-level sensitivity analysis and its remaining assumptions.

## 14. Multiple-comparison correction

**Intuition.** If you screen enough harmless components, the most extreme one can look persuasive by chance. Set a budget for the risk of making *any* false discovery in one prespecified audit. Keep a record of every candidate, including ones that had too few observations.

**Math.** For $m$ independent, continuous, uniform null p-values, the probability of at least one below $\alpha$ is $1-(1-\alpha)^m$. At $m=8$ and $\alpha=0.05$ this is about 0.337. Our components have overlapping complements, so independence is an illustrative assumption only. Holm orders p-values from small to large, tests the $i$-th against $\alpha/(m-i+1)$ and stops at the first failure. Equivalently,

$$
\tilde{p}_{(i)}=\min\left(1,\max_{j\le i}(m-j+1)p_{(j)}\right).
$$

Why does this work under dependence? At the first falsely rejected true null, at least all $m_0$ true nulls were still in play. Some true null had $p\le\alpha/m_0$. For valid marginal p-values the union bound gives probability at most $\alpha$. The guarantee concerns the family that was actually fixed in advance.

**Worked example.** Sorting $(.03,.04,.001,.10)$ gives $(.001,.03,.04,.10)$. Multiply by 4, 3, 2, 1 to get $(.004,.09,.08,.10)$. Running maxima bring the third up to $.09$. Only the third component in the original ordering passes at 5%.

```python
import numpy as np
from blindspot.statistics import holm

p = np.array([.03, .04, .001, .10])
adjusted = holm(p)
np.testing.assert_allclose(adjusted, [.09, .09, .004, .10])
assert list(np.flatnonzero(adjusted <= .05)) == [2]
assert .336 < 1 - .95**8 < .337
```

**In Blindspot.** [`holm` and `validate`](../src/blindspot/statistics.py) assign $p=1$ where either side lacks support. On 1,000 simulated all-null audits, the [simulation](../benchmarks/null_study.py) recorded 29 audits with any corrected rejection and 205 with any unadjusted rejection. Exact tails are discrete. This frequency describes the simulated design alone.

**Common mistakes.** Filtering by observed error first shrinks the apparent family. Repeatedly rerunning with different encoders and reporting the best family spends more error budget. A marginal 95% confidence interval need not agree with the corrected decision.

**Exercises.** Change $.03$ to $.015$. Recalculate the adjusted vector by hand. Design an evaluation in which three encoders are searched on training splits, but only one frozen family goes to confirmation.

**Interview.** How does family-wise error differ from false discovery rate? Explain the probability of any mistake versus the expected false proportion among rejections. State what constitutes one family for your own claims.

## 15. Distribution shift

**Intuition.** A camera trained mostly on clear days may look excellent on average while doing poorly in fog. Changing the number of foggy days can degrade the average even when the model behaves identically within each weather condition. The model can also change behavior *within* a condition.

**Math.** For a partition $G$ and environment $s$, average accuracy is $A_s=\sum_g P_s(G=g)A_{s,g}$. Holding conditional accuracies fixed isolates a composition effect. If support overlaps and the conditional outcome distribution within groups is stable, weighting source rows by $P_t(g)/P_s(g)$ estimates a target mixture. Covariate shift holds $P(Y\mid X)$ fixed, label shift holds $P(X\mid Y)$ fixed, and concept drift changes $P(Y\mid X)$. Differences in group prevalence alone cannot diagnose which occurred.

**Worked example.** Accuracy of 98% on clear and 40% on foggy inputs yields 95.1% at 5% fog and 69% at 50% fog. The minimum stays 40%. A condition missing from the source has no usable density ratio.

```python
import numpy as np

source, target = np.array([.95, .05]), np.array([.5, .5])
acc = np.array([.98, .40])
ratio = target / source
np.testing.assert_allclose([source @ acc, target @ acc, acc.min()], [.951, .69, .4])
np.testing.assert_allclose(source @ (ratio * acc), target @ acc)
assert ratio[1] == 10
```

**In Blindspot.** Read [the Waterbirds protocol](../research/protocol.md) and [the study runner](../benchmarks/study.py). Four recorded groups cross bird type with background. The test split has many more mismatches than training. The ordinary test average, its training-prevalence-weighted counterpart and the minimum answer distinct questions. These groups are used for evaluation. The learner gets no background annotations.

**Common mistakes.** Selecting a policy using test group accuracy leaks outcomes. Inferring calibration stability from unchanged accuracy ignores confidence. A group minimum can be dominated by the sampling noise in one small group. High importance weights also inflate variance.

**Exercises.** Change foggy accuracy to 20% in the target. Separate the change due to composition from the conditional change using the source accuracies as reference. Construct an example where aggregate accuracy increases while both groups deteriorate.

**Interview.** What evidence would separate sampling shift from a broken camera? Specify which unlabeled signals to monitor, then describe a time-stratified labeling plan and how you would check the measurement pipeline.

## 16. Active learning

**Intuition.** An annotation costs time. You have many possible inputs but only a few labels to buy. Choose the inputs before learning their answers. Then measure how the updated classifier performs on a separate fixed test population. A queue full of mistakes can still be a poor training set.

**Math.** Let $L$ be the initial labeled set, $U$ a pool and $S\subseteq U$ a selected batch with $|S|\le b$. Labeling reveals $Y_S$, and training returns $f_{L\cup (S,Y_S)}$. At a fixed budget compare held-out utility $M$ through paired differences $D_s=M(f_{s,\text{policy}})-M(f_{s,\text{random}})$ for the same initial split $s$. One-shot selection fixes the entire batch before revealing any labels. Sequential selection can train and rerank after each round.

**Worked example.** Consider three class-0 probabilities of .95, .51 and .65. Maximum entropy chooses the second row first, then the third. For a binary prediction the margin $|2p-1|$ orders confidence the same way as decreasing certainty under entropy, aside from ties and floating-point effects.

```python
import numpy as np
from blindspot.active_learning import acquire

x = np.eye(3)
p0 = np.array([.95, .51, .65])
p = np.column_stack((p0, 1 - p0))
for policy in ("entropy", "margin"):
    assert acquire(x, p, 2, strategy=policy).indices.tolist() == [1, 2]
small = acquire(x, p, 1, strategy="random", seed=7)
large = acquire(x, p, 3, strategy="random", seed=7)
assert np.array_equal(small.indices, large.indices[:1])
assert len(set(large.indices)) == 3
```

**In Blindspot.** [`acquire`](../src/blindspot/active_learning.py) sees candidate features and probabilities. [The intervention runner](../benchmarks/intervention.py) saves orders before revealing selected labels and refits the same classifier family. In [the SDK example](../examples/waterbirds.py) follow a stable ID from ranking to the refit. The audit itself consumes labels. A fair end-to-end comparison accounts for their alternative use in training.

**Common mistakes.** Tuning the budget on test results overstates gains. Dropping random sampling hides a strong measure of typical coverage. Rewarding errors captured is different from measuring generalization after retraining. Multiple budgets on a shared prefix are correlated.

**Exercises.** Construct two three-class rows for which entropy and margin disagree. Implement a second round with a new head, remove queried IDs and reserve a fresh confirmation set if the discovery model changes.

**Interview.** How would you measure annotation savings? Prespecify a target, compare labels needed to reach it, include setup labels and report failures to reach the target. Do not extrapolate beyond the measured curve.

## 17. Sample acquisition objectives

**Intuition.** One ambiguous item, a near-duplicate of it and a confident example in a previously unreliable region pose different choices. A score can combine uncertainty, prior evidence of failures, variety within the new batch and distance to existing training data. Each term encodes a preference worth testing.

**Math.** For confirmed component $k$, let $s_k=\max(0,\Delta_k)n_k/(n_k+20)$, with $\Delta_k$ its excess error over the complement. Set other severities to zero. With soft membership $r_{ik}$, risk is $R_i=\sum_k r_{ik}s_k$. Define $D(i,S)$ as the minimum Euclidean distance to a unit-normalized vector in the selected set divided by two, with default one for an empty set. Define coverage $D(i,L)$ similarly against the original anchors. The greedy score is

$$
0.35\,H(p_i)/\log C+0.40\,R_i+0.15\,D(i,S)+0.10\,D(i,L).
$$

A distance of one means antipodal unit vectors. The support discount shrinks small groups heuristically. Neither the score nor the discounted excess estimates the chance that labeling this item will improve accuracy.

**Worked example.** A component with 20 errors out of 40 versus 4 out of 40 has excess .40. Its discounted severity is $0.40\times40/60$. Membership .75 in this component yields risk .20. In the first step two equally uncertain orthogonal items differ only through that risk when anchors are absent.

```python
import numpy as np
from blindspot import SliceConfig
from blindspot.active_learning import acquire, severity
from blindspot.statistics import validate

g = np.repeat([0, 1], 40)
e = np.array([1]*20 + [0]*20 + [1]*4 + [0]*36)
v = validate(g, e, SliceConfig(k=2))
r = np.array([[0., 1.], [.75, .25]])
np.testing.assert_allclose(r @ severity(v), [0., .2])
q = acquire(np.eye(2), np.full((2, 2), .5), 1, strategy="failure",
            membership=r, evidence=v)
assert q.indices.tolist() == [1]
np.testing.assert_allclose(q.scores, [.35 + .4 * .2 + .15 + .1])
```

**In Blindspot.** [`AcquisitionPool.rank`](../src/blindspot/active_learning.py) updates distances using the most recent choice. `hybrid` omits risk. Compare it with `failure` to isolate that term, and compare both with entropy. In the main 128-label experiment the difference from entropy had a paired interval crossing zero.

**Common mistakes.** Unscaled terms change their relative importance across class counts. A weight of .40 does not imply 40% of selected examples are failures. Ranking by distance alone can attract outliers. Mixing current-label accuracy into candidate features smuggles targets into the selector.

**Exercises.** Set the membership of both items to .5 and predict the tie break. Add an anchor equal to the preferred item. Recalculate the winner. Compare raw excess, discounted excess and a lower bootstrap endpoint.

**Interview.** Can you claim the risk term helped by beating uniform sampling? Explain why a matched ablation is necessary and why even that comparison is conditional on this family of policies.

## 18. Robust optimization

**Intuition.** A classifier minimizing its average loss can largely ignore an uncommon condition. One intervention is to increase the cost of mistakes on chosen rows. Robust optimization goes further by asking how well a decision performs under a *set* of plausible distributions. A single choice of fixed weights represents just one distribution.

**Math.** For logits $z_i=x_i W+b$, let $p_i=\mathrm{softmax}(z_i)$ and $a_i=w_i/\sum_jw_j$. The fitted head minimizes

$$
J(W,b)=\sum_i a_i\left[\log\sum_c\exp(z_{ic})-z_{i y_i}\right]+\lambda\|W\|_F^2/2.
$$

Differentiating log-sum-exp gives the softmax. For row residuals $E_i=a_i(p_i-e_{y_i})$, $\nabla_W J=X^TE+\lambda W$ and $\nabla_b J=\sum_i E_i$. The intercept is unpenalized. A robust counterpart would minimize the largest loss over a specified set of weights. You need to justify what shifts that set represents.

**Worked example.** Three rows are class 0 and one is class 1. Equal per-class mass assigns normalized weights $(1/6,1/6,1/6,1/2)$. At zero logits the intercept gradient cancels. If the first three inputs are $-1$ and the fourth $+1$, the weight gradient is $(.5,-.5)$. A negative gradient step increases class-1 probability for positive inputs.

```python
import numpy as np
from blindspot.training import LinearHead, class_weights, objective

x = np.array([[-1.], [-1.], [-1.], [1.]])
y = np.array([0, 0, 0, 1])
w = class_weights(y, 2)
loss, grad = objective(np.zeros(4), x, y, w / w.sum(), .001, 2)
np.testing.assert_allclose(loss, np.log(2))
np.testing.assert_allclose(grad, [.5, -.5, 0., 0.], atol=1e-12)
head = LinearHead(2).fit(x, y, weights=w)
assert head.predict_proba([[1.]])[0, 1] > .9
```

**In Blindspot.** [`LinearHead.fit`](../src/blindspot/training.py) normalizes feature rows and uses L-BFGS with an exact gradient. [`failure_weights`](../src/blindspot/active_learning.py) assigns $1+3R_i$ by default. The SDK exposes empirical risk minimization (ERM), inverse class frequency and frozen slice weighting. All three fit fixed objectives. A frozen encoder cannot recover signal it discarded.

**Common mistakes.** Rescaling only the data loss changes the effective penalty. Normalizing over the wrong axis changes the classifier. Upweighting a noisy proxy can hurt both the intended population and the overall average. Selecting regularization by test performance invalidates the evaluation.

**Exercises.** Check one nonzero coefficient by central differences, including the penalty. Change all input features to one and derive the intercept-only optimum under both weighting schemes. Explain any observed optimization warning.

**Interview.** When should you retrain the encoder? Describe a controlled comparison under matched compute, a separate validation split, and a rollback rule for overall degradation.

## 19. Group DRO

**Intuition.** Distributionally robust optimization over groups lets a hypothetical adversary put more mass on groups with larger loss. Think of training for an unknown future mix of *known* groups. The choice and measurement of the groups matter as much as the optimizer.

**Math.** With average group losses $L_g(\theta)$ and probability simplex $\Delta_G$,

$$
\min_\theta\max_{q\in\Delta_G}\sum_g q_g L_g(\theta)=\min_\theta\max_g L_g(\theta).
$$

A convex combination is bounded by its largest entry, and a point mass attains it. One iterative approximation updates $\log q_g\leftarrow\log q_g+\eta L_g$, normalizes $q$ and takes a descent step in $\theta$ on $\sum_g q_g L_g$. Each step tilts the current weights. A single finite step generally leaves mass on several groups. Group log loss and worst-group zero-one accuracy can move differently.

**Worked example.** Begin with masses $(.5,.5)$ and losses $(.2,.8)$. With $\eta=1$ the odds favoring group 2 multiply by $e^{.6}$. Its new mass is approximately .6457, and the tilted loss about .5874. These are teaching calculations.

```python
import numpy as np
from scipy.special import softmax

q = np.array([.5, .5])
loss = np.array([.2, .8])
updated = softmax(np.log(q) + loss)
np.testing.assert_allclose(updated[1], 1 / (1 + np.exp(-.6)))
assert .587 < updated @ loss < .588
assert q @ loss < updated @ loss < loss.max()
```

**In Blindspot.** Read [Sagawa et al.](https://arxiv.org/abs/1911.08731) and compare the update above with the single set of [refit weights](../src/blindspot/sdk.py). Blindspot reports worst recorded group accuracy on Waterbirds, but does **not** train Group DRO. True background tags are unavailable to the selector and refitter. Granting them to a baseline would change its information budget. The [report](../research/report.md) treats such supervision separately.

**Common mistakes.** Average loss over all examples, then multiplying by group counts again, can silently favor common groups. Tiny-group gradients can be noisy. Missing groups in a minibatch have unknown loss. Overfitting all training groups can hide very different generalization gaps. Robustness to mixtures of known groups does not cover every shift.

**Exercises.** Apply three updates with fixed losses. Derive the exact final odds. Design minibatches for rare groups and describe how to normalize the gradient. Draft separate protocols for oracle training groups and data-derived proxies.

**Interview.** Why can regularization or early stopping matter for Group DRO? Consider what the adversary sees once an overparameterized model drives every training loss almost to zero.

## 20. Performance benchmarking

**Intuition.** A faster program that selects different IDs may be solving a different problem. First write an unambiguous reference, then compare output and measure the part that dominates the real workload. Record the hardware, input shape, memory, warm-up, threading and what each timer includes.

**Math.** For $n$ candidates, $a$ anchors, $d$ dimensions and budget $b$, an exact greedy coverage pass takes order $nad$ arithmetic, followed by order $nbd$ distance updates. Recomputing distances to every selected point at every step would cost order $nb^2d$. Updating a vector of current minima saves a factor proportional to the budget. A dense float64 $n$-by-$n$ matrix needs $8n^2$ bytes. At 100,000 rows that is about 74.5 GiB before any other arrays. Blocking controls working memory, with no change to the mathematical distance.

**Worked example.** Use $\|x-y\|^2=\|x\|^2+\|y\|^2-2x^\top y$ for block distances. Compare them with direct differences on a small matrix. The measured time below belongs to your environment. The assertion checks agreement without imposing a flaky speed threshold.

```python
from time import perf_counter
import numpy as np
from blindspot.active_learning import nearest
from blindspot.embeddings import unit_rows

rng = np.random.default_rng(4)
x = unit_rows(rng.normal(size=(256, 16)))
a = unit_rows(rng.normal(size=(33, 16)))
ref = np.linalg.norm(x[:, None] - a[None, :], axis=2).min(axis=1) / 2
np.testing.assert_allclose(nearest(x, a, block=8), ref, atol=1e-12)
times = []
for _ in range(7):
    start = perf_counter()
    nearest(x, a, block=8)
    times.append(perf_counter() - start)
print("median ms", round(1000 * np.median(times), 3))
assert 74 < 8 * 100_000**2 / 2**30 < 75
```

**In Blindspot.** Read [the profile harness](../benchmarks/profile.py) and [performance notes](performance.md). On the reference laptop, sharing discovery axes across five methods reduced median runtime from 128.92 to 62.49 ms. Sharing geometry for eight rankings reduced it from 338.86 to 210.80 ms while traced peak allocation increased from 39.8 to 54.7 MiB. The measurement excludes classifier refits. Record both costs.

**Common mistakes.** An accelerator timer that ends before device synchronization measures submission latency. A warm cache changes I/O. `tracemalloc` misses some native allocations. Reusing a fitted object in only one arm changes the work done. Tiny timing differences can disappear under a different CPU governor.

**Exercises.** Sweep the block size. Alternate reference and candidate order across repeated runs. Compare maximum absolute distance errors and exact top IDs for near duplicates. Estimate the cost of one million rows, then choose a smaller tractable benchmark before attempting it.

**Interview.** How would you diagnose a slow audit? Separate ingestion, model inference, reduction, mixture fitting, validation, ranking and rendering. Profile before proposing an approximation, state its error criterion and test both quality and resource use.

## Capstone • defend a claim independently

1. Reproduce a component's contingency table directly from the saved arrays. State the null, the unit of analysis, the multiplicity family and the sampling limitations.
2. Recompute the ten paired differences at 128 labels using the replay notebook. Explain the contrast with entropy and the cost of obtaining audit labels.
3. Implement one independent baseline. Before running it, write down the split, information budget, metric, stop rule and the outcome that would change your mind. Use a new evaluation sample for a new confirmatory claim.
4. Record the environment, changes, checks and one negative result. Present the difference between what you implemented, what the data support and what remains uncertain.
