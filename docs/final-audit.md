# Release verification · Blindspot 0.1.0

The implementing agent conducted this review on an Apple M5 with 16 GiB running macOS 26.5.1. The independent calculations use separate code paths without importing the estimators. Human peer review and hosted CI remain outstanding. All builds and research outputs stay local.

## What the results support

The [primary protocol](../research/protocol.md) specified a one-shot labeling comparison on Waterbirds before evaluation. Ten paired runs began with 600 training labels and 1,199 additional audit labels each. At 128 new labels, failure-aware selection improved minimum group accuracy by **12.63 percentage points** over random. The paired 95% interval was +9.57 to +15.69. Overall accuracy improved by 1.14 points with an interval of +0.57 to +1.71, clearing the prespecified −1 point margin. Both criteria passed.

The difference from entropy was +0.55 points with an interval from −2.28 to +3.37. At 512 labels entropy had the higher mean minimum. These observations leave the value of the extra failure score unresolved. A separate control obtained 57.91% minimum accuracy by using the audit labels for training and querying 128 random examples. This sacrificed confirmation and changed the training distribution. The [paper](../research/report.md) reports the controlled CIFAR-10 subset, CLINC150 domain classification, ablations and reweighting trade-offs. Inspect paired observations in the offline explorer.

## Reproducibility and numerical checks

|Check|Observed result and evidence|
|---|---|
|Inputs and raw outputs|Fresh pinned downloads, MPS re-encoding and CPU replay matched 16 cache digests, 4,305 numerical arrays and 2,000 simulation records. The separate download cache supplied the final reconstruction after the numerical changes.|
|Decisions and metrics|The [offline verifier](../scripts/verify_results.py) checked 740 classifier records, 2,560 hypotheses, 670 query prefixes and 50 permutation analyses. The records include repeated baseline and control heads.|
|Training alignment|The gradient audit reconstructed training rows and weights. The largest absolute gradient component was 2.65 × 10⁻⁷ against a tolerance of 10⁻⁵. All 730 temperature fits passed the 10⁻⁸ diagnostic with a maximum residual of 5.40 × 10⁻¹⁶. Ten cost controls had no calibration. The 20 weighted checks are conditional on replayed memberships.|
|Numerical summaries|66 JSON documents gave 218,361 identical values and 17 corrected endpoints. The checker evaluated 2,923 resource measurements and 40 thread settings separately.|
|Resampling|All 1,596 distinct bootstrap tables reproduced the original intervals using 3,192,000 paired draws reconstructed and checked after the study.|
|Saved outputs|The SDK reproduced the query order and three matched refits at 128 labels across ten Waterbirds seeds. All 11 figures regenerated. Ten matched byte for byte. The resource plot used fresh timings. The offline explorer matched byte for byte.|

Follow [the reconstruction and verification guide](benchmarks.md) to repeat these checks. Keep new runs separate from the reference, particularly on different hardware.

## Defects found and corrected

- **Numerical boundaries.** Stable scaling now preserves the original prediction across near ties and large common offsets. Extreme training weights and subnormal variances have explicit handling. The Wilson interval uses the smaller normal tail and exact endpoints for zero or full counts. Sixteen error intervals and one accuracy interval originally had tiny positive lower bounds for zero events. The comparison record lists each original value and its correction to zero. The largest correction was 2.21 × 10⁻¹⁷. No decision or displayed estimate changed. The original raw records remain intact.
- **Resampling across versions.** NumPy 1.26.4 and 2.5.5 gave different binomial outcomes even for matching initial random words. The [portable count archive](benchmarks.md#recheck-bootstrap-intervals-across-numpy-versions) removes dependence on a particular binomial sampler during verification. Record the numerical environment for new experiments.
- **Independent roles.** The SDK now tracks IDs across successive selections, head fits and test calls in one audit. Comparisons use the same frozen partition and support rule on both models. Separate stage calls account for newly executed work.
- **Local files and privacy.** Invalid destinations, unsafe links, partial writes, malformed archives, inconsistent registry files and echoed invalid inputs received regression tests. Exporters stage private files before replacement. Review [privacy boundaries](../SECURITY.md) before using sensitive inputs.
- **Installation and display.** Explicit paths fixed editable imports. The replay now measures the kernel profile needed for its runtime figure. The standalone comparison gained a background and a revised narrow layout after tests detected low dark-mode contrast and four overflowing intervals at 320 pixels. PDF layout checks caught a footer collision before distribution.
- **Documentation checks.** A fresh extraction exposed an unnecessary Playwright import in the HTTP walkthrough. The [loopback helper](../scripts/loopback.py) now uses only the app dependencies. The documentation check runs against the installed wheel in the CI configuration. Browser automation remains a separate development check.

## Engineering checks

|Area|Result|
|---|---|
|CPython 3.12.14|183 tests passed with warnings treated as errors and 93% package statement coverage, including a locally constructed Hugging Face classifier and PyTorch feature extraction.|
|CPython 3.11.15 and 3.14.8|Each passed 179 tests with 91% coverage. Four optional framework checks skipped per environment. The 3.11 environment used NumPy 1.26.4, SciPy 1.13.0 and PyYAML 6.0.2. All three environments passed the compact result verifier.|
|Static checks|Ruff formatting and lint, mypy on 22 package modules, Python dependency consistency, frontend formatting, TypeScript and ESLint passed. A clean npm installation and production build reproduced the tracked assets.|
|Interaction|Six frontend tests passed. Chromium exercised twelve states each for synthetic and real-data runs, including keyboard, dark, mobile, import, error and export paths. Automated accessibility checks reported no violations in the tested states. The [offline comparison check](../scripts/check_explorer.py) covered 144 views, 1,152 policy rows and 960 seed pairs without network requests.|
|Examples and report|Two notebooks executed in fresh kernels. Twenty guide snippets, eight Python documentation blocks, three CLI walkthroughs, seven HTTP requests and a background job passed. The PDF proof checked 17 pages, 11 figures, 63 math expressions, 35 bookmarks, 33 HTTPS links and margins.|
|Dependency review|The [reference Python constraints](../requirements/reference-macos-py312.txt) and both npm lockfiles had no known vulnerability findings at audit time. These checks depend on published advisories.|
|Distributions|The build inspector checked the Python source archive, wheel contents and RECORD digests. A fresh offline install ran the SDK, CLI, demo and app extra. A temporary loopback instance served the UI, OpenAPI schema, samples, slices, queue and reports. The installed CLI ran outside the checkout and reproduced all 271 baseline and 1,070 acquisition arrays from cached Waterbirds inputs.|
|Recovery|The [restore rehearsal](release.md#test-a-complete-local-handoff) checked the manifest, all files from the two ZIPs, compact and dense results, feature-based gradients and a fresh clone of the private Git history. Isolated and local builds produced identical wheels and Python source archives. The original repository has no remote.|

## Remaining limits

The [CI workflow](../.github/workflows/ci.yml) is configured for Linux. Hosted CI, Windows, CUDA and other browsers have not been verified. The application assumes a trusted single-user environment. Jobs are transient and data are unencrypted. Resource caps bound inputs but cannot bound every temporary allocation.

Four of ten aware mixtures and three of ten standard mixtures reached the 100-iteration cap. Extending the aware runs to 500 iterations changed one confirmation status. The original analysis retains the capped fits. Repeated test identities, group sizes, one-shot query costs and frozen representations limit extrapolation. See [scientific and operational limitations](limitations.md), [data terms](../THIRD_PARTY.md) and the experiment log. No package, repository or study has been published.
