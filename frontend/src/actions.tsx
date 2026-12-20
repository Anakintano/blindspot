import { useEffect, useState } from "react";
import {
  ArrowRight,
  Download,
  FileCode2,
  FileText,
  Info,
  Play,
} from "lucide-react";
import {
  api,
  post,
  diff,
  endpoint,
  message,
  number,
  pct,
  sliceId,
  strategies,
  type Result,
  type Run,
  type Picked,
  type Queue,
  type Comparison,
} from "./api";
import { CalibrationCharts } from "./charts";
import {
  Details,
  Dialog,
  Empty,
  ErrorMessage,
  PageTitle,
  Pager,
  ReportLink,
  RunSelect,
} from "./ui";

export function Calibration({ doc }: { doc: Result }) {
  const cal = doc.calibration;
  return (
    <>
      <PageTitle
        name="Calibration"
        desc={
          cal.fitted
            ? "Temperature fit on " +
              number(doc.counts.calibration) +
              " rows · scored on " +
              number(doc.counts.confirmation) +
              " separate rows"
            : "Unscaled probabilities on " +
              number(doc.counts.confirmation) +
              " confirmation rows"
        }
      />
      {!cal.fitted && (
        <div className="notice">
          No calibration partition was supplied. Scores are unchanged at T = 1.
        </div>
      )}
      <section className="stats">
        <div>
          <span>Temperature</span>
          <strong>{cal.temperature.toFixed(3)}</strong>
          <small>
            {cal.fitted ? "Fitted on held-out labels" : "No scaling"}
          </small>
        </div>
        {(["ece", "nll", "brier"] as const).map((k) => (
          <div key={k}>
            <span>
              {k === "ece"
                ? "Expected calibration error"
                : k === "nll"
                  ? "Negative log-likelihood"
                  : "Brier score"}
            </span>
            <strong>
              {k === "ece" ? pct(cal.after[k], 2) : cal.after[k].toFixed(4)}
            </strong>
            <small>
              Before{" "}
              {k === "ece" ? pct(cal.before[k], 2) : cal.before[k].toFixed(4)}
            </small>
          </div>
        ))}
      </section>
      <CalibrationCharts doc={doc} />
      <p className="footnote">
        Lower scores are better. Positive temperature scaling preserves class
        order in exact arithmetic. ECE uses ten equal-width confidence bins and
        can hide local miscalibration.
      </p>
    </>
  );
}

export function Acquisition({
  doc,
  run,
  update,
}: {
  doc: Result;
  run: Run;
  update: (q: Queue) => void;
}) {
  const [budget, setBudget] = useState(String(Math.min(32, run.pool_size)));
  const [strategy, setStrategy] = useState("failure");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [page, setPage] = useState(0);
  const [chosen, setChosen] = useState<Picked | null>(null);
  const limit = Math.min(5000, run.pool_size);
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setError("");
    setBusy(true);
    try {
      const q = await post<Queue>(endpoint(run.run_id) + "/recommendations", {
        budget: Number(budget),
        strategy,
      });
      setPage(0);
      update(q);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }
  const counts = doc.slices.map(
    (s) => doc.queue.filter((r) => r.group === s.group).length,
  );
  const size = 10;
  return (
    <>
      <PageTitle
        name="Active learning"
        desc="Select unlabeled samples for inspection. Scores describe ranking, not predicted improvement."
      />
      {run.pool_size === 0 ? (
        <section className="panel">
          <Empty
            title="No unlabeled pool"
            body="Import a new run containing pool_ids, pool_embeddings and pool_probabilities or pool_logits."
          />
        </section>
      ) : (
        <>
          <section className="panel">
            <form className="policy" onSubmit={submit}>
              <label>
                Acquisition strategy
                <select
                  value={strategy}
                  onChange={(e) => setStrategy(e.target.value)}
                >
                  {Object.entries(strategies).map(([id, name]) => (
                    <option key={id} value={id}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Labeling budget
                <input
                  type="number"
                  required
                  min="1"
                  max={limit}
                  step="1"
                  value={budget}
                  onChange={(e) => setBudget(e.target.value)}
                />
              </label>
              <button className="button primary" disabled={busy}>
                {busy ? "Ranking pool…" : "Generate queue"}
                <ArrowRight size={16} />
              </button>
            </form>
            <p className="muted">
              {number(run.pool_size)} available · up to {number(limit)} per
              queue · replaces this run’s previous queue
            </p>
            {error && <ErrorMessage text={error} />}
          </section>
          {!doc.queue_info || !doc.queue.length ? (
            <section className="panel">
              <Empty
                title="Queue is empty"
                body="Select a strategy and a budget, then generate a queue from the unlabeled pool."
              />
            </section>
          ) : (
            <>
              <section className="panel">
                <div className="row between wrap">
                  <h2>Slice coverage</h2>
                  <span className="muted" role="status">
                    {number(doc.queue.length)} ranked ·{" "}
                    {strategies[doc.queue_info.strategy]}
                  </span>
                </div>
                <div className="coverage">
                  {doc.slices.map((s) => (
                    <div key={s.group}>
                      <code>{sliceId(s.group)}</code>
                      <div className="meter">
                        <span
                          style={{
                            width: pct(counts[s.group] / doc.queue.length),
                          }}
                        />
                      </div>
                      <b>{counts[s.group]}</b>
                    </div>
                  ))}
                </div>
                <p className="muted">
                  {doc.queue_info.anchors
                    ? number(doc.queue_info.anchors) +
                      " training anchors available."
                    : "No anchors. Training coverage is constant and core-set reduces to within-batch diversity."}
                </p>
              </section>
              <section className="panel flush">
                <div className="panel-heading">
                  <h2>Labeling queue</h2>
                  <a
                    className="button secondary"
                    download
                    href={endpoint(run.run_id) + "/queue.csv"}
                  >
                    <Download size={15} />
                    Export CSV
                  </a>
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Rank</th>
                        <th>Sample</th>
                        <th>Prediction</th>
                        <th>Confidence</th>
                        <th>Slice</th>
                        <th>Membership</th>
                        <th>Score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {doc.queue
                        .slice(page * size, page * size + size)
                        .map((row) => (
                          <tr key={row.id}>
                            <td>{row.rank}</td>
                            <td>
                              <button
                                className="text-button mono"
                                onClick={() => setChosen(row)}
                              >
                                {row.id}
                              </button>
                            </td>
                            <td>{doc.class_names[row.prediction]}</td>
                            <td>{pct(row.confidence)}</td>
                            <td>{sliceId(row.group)}</td>
                            <td>{pct(row.membership)}</td>
                            <td>{row.score.toFixed(5)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
                <Pager
                  page={page}
                  setPage={setPage}
                  total={doc.queue.length}
                  size={size}
                />
              </section>
            </>
          )}
        </>
      )}
      {chosen && (
        <Dialog title="Unlabeled sample" close={() => setChosen(null)}>
          <Details row={chosen} doc={doc} />
        </Dialog>
      )}
    </>
  );
}

export function CompareRuns({ doc, runs }: { doc: Result; runs: Run[] }) {
  const candidates = runs.filter(
    (r) =>
      r.project === doc.project &&
      r.run_id !== doc.run_id &&
      r.stage === "validated",
  );
  const [other, setOther] = useState(candidates[0]?.run_id ?? "");
  const [data, setData] = useState<Comparison>();
  const [error, setError] = useState("");
  useEffect(() => {
    if (!other) return;
    const controller = new AbortController();
    const query = new URLSearchParams({
      reference: doc.run_id,
      current: other,
    });
    api<Comparison>("/api/compare?" + query, { signal: controller.signal })
      .then((res) => {
        if (!controller.signal.aborted) setData(res);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(message(e));
      });
    return () => controller.abort();
  }, [doc.run_id, other]);
  const fields = [
    ["accuracy", "Accuracy", "rate"],
    ["worst_supported_slice", "Worst supported reference slice", "rate"],
    ["ece", "Expected calibration error", "rate"],
    ["nll", "Negative log-likelihood", "score"],
    ["brier", "Brier score", "score"],
    ["audit_seconds", "Audit duration (s)", "resource"],
    ["process_peak_mib", "Process peak RSS (MiB)", "resource"],
  ] as const;
  return (
    <>
      <PageTitle
        name="Model comparison"
        desc="Both versions must have identical confirmation IDs, class order and ground truth."
      />
      {candidates.length === 0 ? (
        <section className="panel">
          <Empty
            title="A second model is needed"
            body="Import a second set of predictions for the same rows in this project."
          />
        </section>
      ) : (
        <section className="panel row between wrap">
          <div>
            <span className="muted">Reference</span>
            <h3>
              {doc.model_name} · {doc.run_id}
            </h3>
          </div>
          <label className="field">
            Compare against
            <RunSelect
              runs={candidates}
              value={other}
              change={(id) => {
                setError("");
                setData(undefined);
                setOther(id);
              }}
              label="Compare against"
            />
          </label>
        </section>
      )}
      {error && <ErrorMessage text={error} />}
      {other && !error && !data && <div role="status">Matching samples…</div>}
      {data && (
        <>
          <section className="panel flush">
            <div className="panel-heading">
              <h2>Matched performance</h2>
              <span className="muted">{number(data.n)} samples</span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>{data.reference}</th>
                    <th>{data.current}</th>
                    <th>Change</th>
                  </tr>
                </thead>
                <tbody>
                  {fields.map(([field, label, kind]) => {
                    const a = data.before[field],
                      b = data.after[field];
                    const formatter = (n: number | null) =>
                      n == null
                        ? "—"
                        : kind === "rate"
                          ? pct(n, 2)
                          : n.toFixed(kind === "resource" ? 3 : 4);
                    return (
                      <tr key={field}>
                        <td>{label}</td>
                        <td>{formatter(a)}</td>
                        <td>{formatter(b)}</td>
                        <td>
                          {a == null || b == null
                            ? "—"
                            : kind === "rate"
                              ? diff(b - a)
                              : (b - a > 0 ? "+" : "") + (b - a).toFixed(4)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
          <section className="panel flush">
            <div className="panel-heading">
              <h2>Accuracy by reference slice</h2>
              <span className="muted">
                {data.groups.filter((g) => g.regression).length} declines
              </span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Slice</th>
                    <th>Samples</th>
                    <th>Before</th>
                    <th>After</th>
                    <th>Change</th>
                    <th>Review</th>
                  </tr>
                </thead>
                <tbody>
                  {data.groups.map((r) => (
                    <tr key={r.group}>
                      <td>{sliceId(r.group)}</td>
                      <td>{number(r.n)}</td>
                      <td>{pct(r.before)}</td>
                      <td>{pct(r.after)}</td>
                      <td>{diff(r.delta)}</td>
                      <td className={r.regression ? "incorrect" : "correct"}>
                        {r.regression
                          ? "Regression"
                          : r.delta > 0
                            ? "Increase"
                            : "Unchanged"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
          <p className="footnote">
            Both minima use the reference groups that met the sample size
            threshold. Changes are descriptive. If confirmation informed
            retraining, use a new test set for performance claims. Runtime
            covers the audit. Peak RSS includes previous work in this process.
          </p>
        </>
      )}
    </>
  );
}

export function Reports({ doc }: { doc: Result }) {
  return (
    <>
      <PageTitle
        name="Research reports"
        desc="Generate a portable record of the current audit."
      />
      <section className="panel flush">
        <div className="report-option">
          <FileText size={25} />
          <div>
            <h2>Diagnostic report</h2>
            <p className="muted">
              Standalone HTML with figures, intervals, example IDs and method
              settings.
            </p>
          </div>
          <ReportLink doc={doc} label="Download HTML" />
        </div>
        <div className="report-option">
          <FileCode2 size={25} />
          <div>
            <h2>Full audit artifact</h2>
            <p className="muted">
              JSON includes sample-level predictions, metadata, source previews
              and any queue.
            </p>
          </div>
          <ReportLink doc={doc} format="json" label="Download JSON" />
        </div>
      </section>
      <section className="panel">
        <h2>Run record</h2>
        <dl>
          <dt>Run</dt>
          <dd>{doc.run_id}</dd>
          <dt>Model</dt>
          <dd>{doc.model_name}</dd>
          <dt>Dataset</dt>
          <dd>{doc.dataset_name}</dd>
          <dt>Discovery</dt>
          <dd>
            {doc.diagnostics.method} · {doc.diagnostics.dimensions} dimensions
          </dd>
          <dt>Seed</dt>
          <dd>{doc.seed}</dd>
          <dt>Bootstrap draws</dt>
          <dd>{number(doc.config.bootstrap)}</dd>
          <dt>Calibration / discovery / confirmation</dt>
          <dd>
            {doc.counts.calibration} / {doc.counts.discovery} /{" "}
            {doc.counts.confirmation}
          </dd>
          <dt>Input SHA-256</dt>
          <dd className="mono break">{doc.input_sha256}</dd>
        </dl>
        <p className="muted row">
          <Play size={14} />
          Repeat the audit with the same input file, settings and software
          versions.
        </p>
      </section>
      <div className="notice">
        <Info size={17} />
        Check exported files for sensitive identifiers and attributes before
        sharing.
      </div>
    </>
  );
}
