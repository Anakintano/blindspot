# Cost on the reference laptop

Apple M5, 16 GiB unified memory, macOS 26.5.1, Python 3.12.14. See the version and thread fields in the [timings](../results/profile/kernels.json). These numbers describe one machine and test corpus. Battery, thermal state, other process activity and OS file caches were uncontrolled. Time the exact workload you plan to deploy.

An [initial cProfile run](../results/profile/initial.json) on seed 11 put 0.121 s of 0.312 s of audit time in six SVDs. This included one extra two-dimensional visualization fit. Ranking took 0.671 s with 0.400 s in 2,048 distance updates and 0.110 s in 512 BADGE updates. These are instrumented times during other workloads. The following comparisons use fresh paired timings.

|Waterbirds kernel|Independent or earlier implementation, ms|Shared or blocked, ms|Traced peak MiB, first → second|
|---|---:|---:|---:|
|Normalize 11,788 × 512 float32 inputs|7.86|7.43|138.5 → 47.1|
|Open features and read 600 rows, eager vs memory map|1.17|0.38|24.2 → 1.2|
|Fit and assign five discovery methods|128.92|62.49|19.6 → 19.4|
|Rank eight policies on 3,795 candidates with 600 anchors, budget 512|338.86|210.80|39.8 → 54.7|

Medians of six runs alternating order after one validation pass. Each measured call constructs its own objects. Peak allocation tracing is a separate execution with `tracemalloc`. It omits untracked native, OS page cache and device memory. The warm file test excludes digest verification. The API and study loader check integrity separately. These measurements compare computation kernels and exclude downstream refitting. The original benchmark artifacts retain independent timing for each method and policy.

`blindspot.discovery.fit_family` fits discovery axes once and copies their small fitted parameters before separate clustering. `blindspot.active_learning.AcquisitionPool` holds fixed normalized rows, deterministic coverage distances and a size-bounded least-recently-used cache of distances to recently selected examples. No labels or selection state are cached. The 32 MiB limit covers row payloads only. `cache_mib=0` disables them. For one policy use `acquire` to avoid this cache. Tests cover geometry reuse, disabled caching, input mutation and exact match of memberships, scores and order. Row normalization works in blocks in an independent float64 output array. Raw features are never altered.

For a different device run from the repository root after preparing Waterbirds.

```sh
VECLIB_MAXIMUM_THREADS=2 python -m benchmarks.profile --output .local/profile
VECLIB_MAXIMUM_THREADS=4 python -m benchmarks.profile --devices cpu mps --repeats 5 --output .local/profile
```

The [device sweep](../results/profile/devices.json) uses 96 transformed images from the archive, a warm-up at each shape and five timed forward passes. Each includes host transfers and waits for CPU outputs. It excludes image decoding, transforms and model load. At batch sizes 1, 8 and 32, CPU throughput was 164, 179 and 178 images/s, and MPS throughput was 435, 793 and 809 images/s. Minimum feature cosine vs the CPU batch-1 reference exceeded 0.999999 on this subset. Accelerator compatibility is tested on this machine only. CUDA is an optional code path with no performance claim.

## Sizing a run

A dense 100,000 × 512 float64 matrix alone takes about 391 MiB. An SDK audit also owns validated inputs, logits and probabilities, split views or copies, axes, candidate scores and temporary SVD storage. The dashboard additionally materializes metadata and sample records. Leave substantial headroom. Narrow the candidate sample or reduce dimensions upstream if needed. Store fixed arrays in separate NPY columns, use memory maps and stream model batches. Compressed NPZ is for interchange, not a memory map. Exact greedy ranking costs one pass over all rows per query, in addition to the anchor comparison. BADGE uses the dot product of outer products and avoids an n × C × d allocation. Out-of-core PCA, approximate nearest neighbors and distributed jobs are future work. No million-row interactive claim is made.
