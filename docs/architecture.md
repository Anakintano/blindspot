# Architecture and trust boundary

```mermaid
flowchart LR
  user[Trusted local model] --> convert[Batch adapters]
  arr[Numeric predictions] --> validate[Schema and ID checks]
  convert --> validate
  validate --> cal[Calibration only]
  cal --> disc[Discovery only · PCA and mixture]
  disc --> conf[Independent confirmation · all groups]
  conf --> acq[Label-free pool scoring]
  acq --> select[Selected IDs]
  select --> reveal[Reveal selected labels]
  reveal --> fit[Refit head]
  fit --> test[Untouched evaluation]
  conf --> audit[Audit artifact]
  test --> audit
  audit --> cli[CLI and offline report]
  audit --> local[Local job API]
  local --> ui[React browser]
```

The numerical package owns the data and mathematical contracts. An adapter produces one row per stable ID. A callback or in-memory model runs in the caller's Python trust domain. Imported files are data only. The discovery fit cannot receive confirmation labels. Transfer receives probabilities and embeddings. Group annotations are outside the selection interface and are used for benchmark reporting only. A distinct evaluation module may join them after decisions are frozen.

The application is a local monolith. Use SQLite transactions for small metadata, separate non-executable numeric arrays for dense vectors and JSON for inspectable summaries. A run ID is a validated key, never a user-specified path. The CLI and API use the same orchestration. The browser only consumes API artifacts and explicitly marked demonstrations. No third-party inference APIs or telemetry. Progress and worker failures must be visible. Measurements, plots and tables flow from the same run artifacts.

See [the protocol](../research/protocol.md) for boundaries between sample roles and [the project plan](plan.md) for resource targets.

## Processes and persistence

```mermaid
flowchart TB
    browser[React workbench] -->|same origin HTTP| api[FastAPI on 127.0.0.1]
    api -->|202 + job ID| worker[Bounded single worker]
    api -->|read or recommend| registry[Store]
    worker --> registry
    cli[Console commands] --> registry
    registry -->|settings, stage, digest, snapshot| db[(SQLite)]
    registry -->|validated copy| inputs[(Private NPZ files)]
    registry -->|verify digest and replay| sdk[Audit and refit SDK]
    models[Python caller with trusted model] --> sdk
    sdk --> numeric[NumPy and SciPy]
    sdk --> reports[HTML and JSON reports]
    registry --> csv[Queue CSV]
    studies[Benchmark runners] --> numeric
    columns[(Memory-mapped NPY columns)] --> studies
    studies --> records[JSON and numeric archives]
    records --> verifier[Independent verifier]
    records --> plots[Tables, figures and paper]
```

**Python path.** A caller can stay entirely inside the SDK. [Adapters](../src/blindspot/adapters.py) are trusted code. [Batch](../src/blindspot/core.py) copies validated numeric inputs. [Auditor](../src/blindspot/sdk.py) owns the configuration and prepares role-specific data. A fitted audit holds the transfer rule, evidence and latest recommendation. A [refit](../src/blindspot/refit.py) owns a new head and an exclusion set for evaluation.

**Registry path.** [Store](../src/blindspot/storage.py) copies an NPZ into a temporary file, validates its fields, computes SHA-256 and registers a unique key under a SQLite write transaction. Processing verifies the stored copy before replay. Stages progress from imported to prepared, discovered and validated. A compressed schema-1 JSON snapshot supports later inspection without fitting again. Generating a new queue replays discovery, checks the confirmation assignments against the snapshot and replaces the previous queue. Keep external copies of orders needed for analysis. SQLite and the file system do not share one atomic transaction. A crash can leave an unreferenced private file. See [recovery](troubleshooting.md).

**Application path.** [FastAPI](../src/blindspot/api.py) serves the same-origin UI and routes heavy operations through a local lock. Jobs are in memory. Stored inputs and successful reports survive a server restart. The browser receives JSON observations and approved inline previews. Paginated responses reduce transfer size but the current backend hydrates a whole snapshot. Plan memory for bounded interactive runs. There is no remote inference, telemetry, multi-tenant authorization, durable task broker or background monitoring.

**Research path.** The [study runner](../benchmarks/study.py) loads memory-mapped precomputed feature columns. The [intervention runner](../benchmarks/intervention.py) computes label-free orders and reveals only the selected training labels. The [independent checker](../scripts/verify_results.py) re-derives held-out statistics from the resulting records, without calling the package's estimators. Plots and tables are built from saved results. A report is a written interpretation, so changes require manual review of the claims.
