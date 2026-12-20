# Local HTTP API

Start `blindspot dashboard --demo` from an environment with the `app` extra. Base URL `http://127.0.0.1:8765`. The app and API share one origin. The OpenAPI schema is available locally at `/openapi.json`. Hosted interactive documentation is disabled. See [the boundary](../SECURITY.md) before integrating.

Every write must include `X-Blindspot: 1` and a valid bounded `Content-Length`. Use fixed-length bodies. Standard HTTP clients set the length for strings and files. Chunked transfer is rejected. Browser requests must originate on the same local origin. The header reduces cross-site writes and provides no protection against another program on the computer. This is a trusted, single-user service.

## Read a result and rank a pool

```sh
curl -fsS http://127.0.0.1:8765/api/runs
curl -fsS 'http://127.0.0.1:8765/api/runs/sensor-original/samples?errors_only=true&limit=3'
curl -fsS -H 'X-Blindspot: 1' -H 'Content-Type: application/json' \
  --data '{"budget":16,"strategy":"failure"}' \
  http://127.0.0.1:8765/api/runs/sensor-original/recommendations
curl -fsS -o queue.csv http://127.0.0.1:8765/api/runs/sensor-original/queue.csv
```

## Import and run a new audit

From another terminal, `blindspot init http-demo` creates data for this example. Use fresh project and run IDs if you repeat it.

```sh
curl -fsS -H 'X-Blindspot: 1' -H 'Content-Type: application/json' \
  --data '{"project":"local-lab","name":"Local lab"}' \
  http://127.0.0.1:8765/api/projects
curl -fsS -H 'X-Blindspot: 1' -F file=@http-demo/predictions.npz \
  -F 'settings={"model_name":"Sensor","dataset_name":"Synthetic","slices":{"k":5},"seed":17}' \
  http://127.0.0.1:8765/api/projects/local-lab/runs/model-01
curl -fsS -H 'X-Blindspot: 1' --data '' http://127.0.0.1:8765/api/runs/model-01/audit
```

The last response contains an `id`. Poll `GET /api/jobs/{id}` until `state` is `succeeded` or `failed`. Then retrieve `GET /api/runs/model-01/result`. The server restricts compute-intensive work to a single worker. Duplicate in-flight submissions for one run share a job. The queue permits up to eight pending audits. Job state is transient and old completed records can expire. Run data survive process restarts. For a restart check the run stage and resubmit any incomplete audit.

|Method|Path|Input or result|
|---|---|---|
|GET, POST|`/api/projects`|List projects, or create one with `project` and `name` (201)|
|POST|`/api/demo`|Load matched, clearly synthetic examples (201)|
|POST|`/api/projects/{project}/runs/{run_id}`|Multipart `file` and optional `settings` JSON string up to 16,384 characters. Validates and registers the archive (201)|
|GET|`/api/runs`, `/api/runs/{run_id}`|Run summaries or one record with digest, settings, pool size and stage|
|POST|`/api/runs/{run_id}/audit`|Queue an audit and return the job (202)|
|GET|`/api/jobs/{id}`|Job ID, run ID, state and human-readable stage|
|GET|`/api/runs/{run_id}/result`|Full schema-1 [snapshot](formats.md#output-schema-1)|
|GET|`/api/runs/{run_id}/slices`|Evidence for every candidate, including insufficient support|
|GET|`/api/runs/{run_id}/samples`|Optional zero-based `group` filter, `errors_only`, `offset` ≥ 0 and `limit` of 1–500, default 100. Returns `total` and `rows`|
|POST|`/api/runs/{run_id}/recommendations`|Strict integer `budget` 1–5,000 and optional `strategy`. Returns `queue` and `queue_info`. Requires an unlabeled pool|
|GET|`/api/runs/{run_id}/queue.csv`|Download the latest nonempty queue|
|GET|`/api/compare?reference=A&current=B`|Paired comparison with A's slice assignments|
|GET|`/api/runs/{run_id}/report.html` or `report.json`|Download a summary or full audit|

The API returns a JSON `detail` on request failures. Check status 400 for invalid operations or archives, 403 for origin or header rejection, 404 for unknown resources, 411 for missing length, 413 for size limits, 422 for schema errors and 429 for a full worker queue. A failed background job reports a short recovery message. Use the CLI on a trusted local copy to investigate a detailed input error. Keep reports, IDs, logs and payloads private.
