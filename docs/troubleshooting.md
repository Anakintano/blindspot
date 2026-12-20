# Troubleshooting

Start with `python -c "import sys, blindspot; print(sys.executable, blindspot.__file__)"`, `blindspot --help` and `blindspot runs --json`. Keep logs local and avoid including sample content in support requests.

|Symptom|Check and recover|
|---|---|
|Command missing or wrong package|Activate the environment used for installation. Try `python -m blindspot --help`. Install from the local checkout or wheel and verify that `blindspot-audit` is the owning distribution|
|Missing Uvicorn, FastAPI, Torch or notebook imports|Install the [required extras](installation.md#extras) into the same interpreter and run `python -m pip check` or `uv pip check`|
|No runs in the dashboard|Use the same working directory or explicitly pass the same `--home` to every command. Check `BLINDSPOT_HOME`|
|Run ID already exists|Inspect the existing record, then use a new `--run-id` for a new input. Do not repurpose a stored ID|
|Port occupied or blocked|Stop your earlier local process or use `blindspot dashboard --port 8766`. Visit the exact local host and port, without a remote proxy|
|Browser write rejected|Use the bundled same-origin UI. For your own client provide `X-Blindspot: 1`, a fixed-length body and the correct content type. See [HTTP API](http.md)|
|Import rejected|Check [array names, types and limits](formats.md), UTF-8 JSON metadata, class column order, file extension and overlapping IDs. Test the same file with `read_batches` before changing limits|
|Class counts disagree or probabilities invalid|Provide two columns for binary probabilities, check finite raw scores, recompute argmax and use integer labels from zero to `C-1`. Round only for display|
|Not enough discovery rows|Reserve more independent data or choose a smaller prespecified family. If outcomes have already been reviewed, use fresh confirmation observations|
|No confirmed candidates|Inspect support, adjusted p-values and uncertainty. A null result is valid. Avoid changing settings repeatedly on confirmation to force a result|
|EM did not converge|Inspect `diagnostics.objective` and `converged`. Report the original capped run. Treat a larger cap or different seed as sensitivity analysis unless fixed in advance|
|Missing preview|Supply a small supported `image` data URL or `input` text field. Paths are never read. Otherwise join sample IDs to your source data locally|
|Queue cannot be generated|Check for a validated audit, an unlabeled disjoint pool, a positive budget within the pool and a supported strategy. Pass `--run-id` when several runs qualify|
|Refit rejects returned labels|Use the exact original string IDs from the latest SDK queue and one valid integer class per ID. The CSV may prefix formula-like IDs. Retain all training classes and keep test IDs separate|
|Model comparison fails|Ensure identical confirmation ID sets and labels, and identical class names in the same order. Use explicit partitions when automatic splits would differ|
|Slow or memory-intensive audit|Reduce width upstream using a separately fitted transform, bound the observation count, lower batch sizes and limit CPU threads. Keep an independent sample. Read [sizing notes](performance.md)|
|Cache or input digest mismatch|Stop using that copy. Preserve it for diagnosis, then use a new private download directory or reimport a verified original under a new run ID. Do not edit expected hashes to pass a check|
|Research plotting fails|Generate all three studies, the profile, ablations and sensitivities under a single results root. Use the documented [full replay](benchmarks.md#full-reconstruction). A single CLI benchmark omits some of these files|
|Exact replay differs|Check platform, dependency constraints, thread counts, model revisions and device. Inspect the first mismatched intermediate. Compare estimates and report deviations on other hardware|
|Browser proof cannot find Chromium or axe|Install `python -m playwright install --only-shell chromium`. For UI tests run `npm ci --prefix frontend`. For the PDF use `npm ci --prefix scripts/paper --ignore-scripts`|

## Recover after interruption

1. Stop the app. Copy the entire private home to a safe private backup if records matter. Keep related SQLite journal files together.
2. Run `blindspot runs --home PATH --json`. A successful validated result remains available. For an imported or partial run, use `blindspot validate --home PATH --run-id ID`. In-memory job IDs do not survive restarts.
3. An interrupted import may leave an orphaned file. Do not manually edit the database to force registration. Use a new run ID and the verified original NPZ. For a damaged registry choose a new private home and reimport. Keep the earlier copy until the new one is verified.
4. Recreate queues with the original settings and seeds. Compare the original exported order if present. If assignments change, register a new audit and record the environment change.

For a fresh demo or test workspace select another `--home` directory. No global reset is needed.
