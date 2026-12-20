import { useMemo, useState } from "react";
import {
  ArrowDown,
  ArrowRight,
  ArrowUp,
  ArrowUpRight,
  CheckCircle2,
  ChevronRight,
  Crosshair,
  Database,
  Layers3,
  Search,
  SlidersHorizontal,
} from "lucide-react";
import {
  diff,
  formatP,
  interval,
  number,
  pct,
  sliceId,
  type Result,
  type Sample,
  type Slice,
} from "./api";
import {
  Details,
  Empty,
  InputPreview,
  PageTitle,
  Pager,
  ReportLink,
  StatusPill,
} from "./ui";
import { Intervals, Scatter } from "./charts";

export type Navigation = {
  doc: Result;
  openSlice: (s: Slice) => void;
  openSample: (row: Sample) => void;
  inspect: (group: number) => void;
  explore: () => void;
  slices: () => void;
};

function MetricStrip({ doc }: { doc: Result }) {
  const count = doc.counts;
  return (
    <section aria-label="Confirmation metrics" className="stats">
      <div>
        <span>Overall accuracy</span>
        <strong>{pct(doc.metrics.accuracy)}</strong>
        <small>
          {number(count.confirmation - count.errors)} of{" "}
          {number(count.confirmation)} correct
        </small>
      </div>
      <div>
        <span>Worst supported slice</span>
        <strong>{pct(doc.metrics.worst_supported_slice)}</strong>
        <small>
          {doc.metrics.worst_supported_slice != null
            ? diff(doc.metrics.worst_supported_slice - doc.metrics.accuracy) +
              " vs. overall accuracy"
            : "No supported slice"}
        </small>
      </div>
      <div>
        <span>Prediction errors</span>
        <strong>{number(count.errors)}</strong>
        <small>
          {pct(count.errors / count.confirmation)} of confirmation rows
        </small>
      </div>
      <div>
        <span>Confirmed slices</span>
        <strong>
          {count.confirmed}
          <em> / {count.candidates}</em>
        </strong>
        <small>Holm correction · α {doc.config.alpha}</small>
      </div>
    </section>
  );
}

type SortKey = "error_rate" | "n" | "adjusted_p" | "group" | "vs_overall";

export function SliceTable({
  nav,
  compact = false,
}: {
  nav: Navigation;
  compact?: boolean;
}) {
  const [status, setStatus] = useState("all");
  const [sort, setSort] = useState<SortKey>("error_rate");
  const [ascending, setAscending] = useState(false);
  const { doc } = nav;
  const shown = doc.slices
    .filter((s) => status === "all" || s.status === status)
    .sort((a, b) => {
      const x = a[sort],
        y = b[sort];
      if (x === null) return y === null ? 0 : 1;
      if (y === null) return -1;
      return (ascending ? 1 : -1) * (x - y);
    });
  function heading(key: SortKey, label: string) {
    const Icon = ascending ? ArrowUp : ArrowDown;
    return (
      <th
        aria-sort={
          sort === key ? (ascending ? "ascending" : "descending") : "none"
        }
      >
        <button
          aria-label={"Sort by " + label}
          onClick={() => {
            setSort(key);
            setAscending(
              sort === key
                ? !ascending
                : key === "group" || key === "adjusted_p",
            );
          }}
        >
          {label}
          {sort === key && <Icon size={13} />}
        </button>
      </th>
    );
  }
  return (
    <section className="panel flush">
      <div className="panel-heading">
        <h2>
          {compact ? "Failure slices" : "All candidates"}{" "}
          <span className="count">{doc.slices.length}</span>
        </h2>
        {compact ? (
          <button className="text-button" onClick={nav.slices}>
            View all <ArrowRight size={14} />
          </button>
        ) : (
          <label className="filter">
            <SlidersHorizontal size={14} />
            <select
              aria-label="Validation status"
              value={status}
              onChange={(e) => setStatus(e.target.value)}
            >
              <option value="all">All decisions</option>
              <option value="confirmed">Confirmed</option>
              <option value="unconfirmed">Unconfirmed</option>
              <option value="insufficient">Low support</option>
            </select>
          </label>
        )}
      </div>
      {shown.length === 0 ? (
        <Empty
          title="No matching slices"
          body="Try a different validation status."
        >
          <button className="button secondary" onClick={() => setStatus("all")}>
            Clear filter
          </button>
        </Empty>
      ) : (
        <div className="table-wrap">
          <table className="slices">
            <thead>
              <tr>
                {heading("group", "Slice")}
                {heading("n", "Samples")}
                {heading("error_rate", "Error rate")}
                <th>95% CI</th>
                {heading("vs_overall", "vs. overall")}
                {!compact && heading("adjusted_p", "Holm p")}
                <th>Decision</th>
                <th aria-label="Inspect" />
              </tr>
            </thead>
            <tbody>
              {(compact ? shown.slice(0, 5) : shown).map((s) => (
                <tr key={s.group}>
                  <td>
                    <button
                      className="link-row"
                      onClick={() => nav.openSlice(s)}
                    >
                      <code className="slice-id">{sliceId(s.group)}</code>
                      <span>{s.description}</span>
                    </button>
                  </td>
                  <td>{number(s.n)}</td>
                  <td className="strong">{pct(s.error_rate)}</td>
                  <td>{interval(s.ci)}</td>
                  <td
                    className={
                      s.vs_overall != null && s.vs_overall > 0
                        ? "incorrect"
                        : ""
                    }
                  >
                    {diff(s.vs_overall)}
                  </td>
                  {!compact && <td>{formatP(s.adjusted_p)}</td>}
                  <td>
                    <StatusPill status={s.status} />
                  </td>
                  <td>
                    <button
                      onClick={() => nav.openSlice(s)}
                      aria-label={"Open slice " + sliceId(s.group)}
                      className="icon"
                    >
                      <ChevronRight size={16} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function Overview({ nav }: { nav: Navigation }) {
  const { doc, openSample, openSlice, explore } = nav;
  const [highlight, setHighlight] = useState<number>();
  const [mode, setMode] = useState<"outcome" | "slice">("outcome");
  return (
    <>
      <PageTitle
        name="Audit overview"
        desc={
          <>
            <Database size={14} />
            {doc.dataset_name}
            <span className="sep" />
            {number(doc.counts.confirmation)} confirmation samples
            <span className="sep" />
            <span className="success-label">
              <CheckCircle2 size={14} />
              Complete
            </span>
          </>
        }
      >
        <ReportLink doc={doc} />
      </PageTitle>
      <MetricStrip doc={doc} />
      {doc.diagnostics.converged === false && (
        <div className="notice">
          EM reached its iteration limit. Check stability before relying on
          these slices.
        </div>
      )}
      <div className="split summary">
        <section className="panel">
          <div className="row between">
            <h2>Embedding map</h2>
            <div className="segments" aria-label="Color points by">
              <button
                aria-pressed={mode === "outcome"}
                onClick={() => setMode("outcome")}
              >
                Outcome
              </button>
              <button
                aria-pressed={mode === "slice"}
                onClick={() => setMode("slice")}
              >
                Slice
              </button>
            </div>
          </div>
          <p className="muted">PCA · 2D distances can be distorted.</p>
          <Scatter
            doc={doc}
            mode={mode}
            selected={null}
            choose={openSample}
            active={highlight}
            expand={explore}
          />
        </section>
        <section className="panel">
          <div className="row between">
            <h2>Error by slice</h2>
            <button
              className="icon"
              onClick={nav.slices}
              aria-label="View all slice evidence"
            >
              <ArrowUpRight size={17} />
            </button>
          </div>
          <p className="muted">
            {doc.slices.length > 8
              ? "Eight highest observed error rates"
              : "Independent confirmation sample"}
          </p>
          <Intervals doc={doc} open={openSlice} highlight={setHighlight} />
        </section>
      </div>
      <SliceTable nav={nav} compact />
      <div className="footnote">
        Worst slice uses supported groups only. Interval estimates are marginal.
        Slice membership does not establish causation.
      </div>
    </>
  );
}

export function Discovery({ nav }: { nav: Navigation }) {
  const { doc } = nav;
  return (
    <>
      <PageTitle
        name="Failure discovery"
        desc={
          number(doc.counts.discovery) +
          " discovery rows · " +
          number(doc.counts.confirmation) +
          " independent confirmation rows"
        }
      >
        <ReportLink doc={doc} />
      </PageTitle>
      <div className="notice">
        <Layers3 size={18} />
        <span>
          <b>
            {doc.counts.confirmed} of {doc.counts.candidates} confirmed.
          </b>{" "}
          Each slice is tested against its complement using one-sided Fisher
          tests with Holm correction at α = {doc.config.alpha}. Both sides
          require at least {doc.config.min_support} rows.
        </span>
      </div>
      <SliceTable nav={nav} />
      <div className="footnote">
        Table deltas use cohort error. Open a row to see the tested contrast
        against the rest. Associations are computed on discovery rows. Intervals
        are marginal.
      </div>
    </>
  );
}

export function SliceDetails({
  nav,
  slice: s,
}: {
  nav: Navigation;
  slice: Slice;
}) {
  const { doc } = nav;
  const examples = s.examples.map((id) =>
    doc.samples.find((row) => row.id === id)!,
  );
  return (
    <div className="stack">
      <div>
        <div className="row between">
          <StatusPill status={s.status} />
          <code>{s.discovery_n} discovery rows</code>
        </div>
        <h3>{s.description}</h3>
        <p className="muted">
          Discovery associations are descriptive. Check source inputs for
          context.
        </p>
      </div>
      <dl>
        <dt>Errors / confirmation rows</dt>
        <dd>
          {s.errors} / {s.n}
        </dd>
        <dt>Error rate</dt>
        <dd>{pct(s.error_rate)}</dd>
        <dt>95% Wilson interval</dt>
        <dd>{interval(s.ci)}</dd>
        <dt>Complement error</dt>
        <dd>{pct(s.complement)}</dd>
        <dt>Excess vs. complement</dt>
        <dd>{diff(s.difference)}</dd>
        <dt>95% bootstrap interval</dt>
        <dd>
          {s.difference_ci ? s.difference_ci.map(diff).join(" to ") : "—"}
        </dd>
        <dt>Holm-adjusted p</dt>
        <dd>{formatP(s.adjusted_p)}</dd>
      </dl>
      {s.status === "insufficient" && (
        <p>
          Insufficient support for testing. Collect more independent examples.
        </p>
      )}
      {s.associations.length > 0 && (
        <div>
          <h3>Discovery associations</h3>
          {s.associations.map((a) => (
            <p key={a.field + a.value} className="muted">
              {a.field} · {a.value} — {pct(a.share)} in this slice,{" "}
              {pct(a.baseline)} overall
            </p>
          ))}
        </div>
      )}
      {examples.length > 0 && (
        <div>
          <h3>Representative samples</h3>
          <p className="muted">Errors first, then highest membership</p>
          <div className="examples">
            {examples.map((row) => (
              <button key={row.id} onClick={() => nav.openSample(row)}>
                <InputPreview row={row} compact />
                <code>{row.id}</code>
                <span className={row.correct ? "correct" : "incorrect"}>
                  {row.correct ? "Correct" : "Error"}
                </span>
                <ChevronRight size={15} />
              </button>
            ))}
          </div>
        </div>
      )}
      {s.n > 0 && (
        <button className="button primary" onClick={() => nav.inspect(s.group)}>
          Inspect {number(s.n)} samples <ArrowRight size={16} />
        </button>
      )}
    </div>
  );
}

export function Explorer({ nav }: { nav: Navigation }) {
  const { doc } = nav;
  const [mode, setMode] = useState<"outcome" | "slice">("slice");
  const [group, setGroup] = useState("all");
  const [sample, setSample] = useState(
    () => doc.samples.find((r) => !r.correct) ?? doc.samples[0],
  );
  const points = doc.samples.filter(
    (r) => group === "all" || r.group === Number(group),
  );
  return (
    <>
      <PageTitle
        name="Embedding explorer"
        desc="Principal components fitted on discovery rows. Two-dimensional distances may be distorted."
      />
      <div className="split inspect">
        <section className="panel">
          <div className="toolbar">
            <select
              aria-label="Show slice"
              value={group}
              onChange={(e) => {
                setGroup(e.target.value);
                setSample(
                  doc.samples.find(
                    (r) =>
                      e.target.value === "all" ||
                      r.group === Number(e.target.value),
                  )!,
                );
              }}
            >
              <option value="all">All slices</option>
              {doc.slices
                .filter((s) => s.n > 0)
                .map((s) => (
                  <option key={s.group} value={s.group}>
                    {sliceId(s.group)} · {s.n} rows
                  </option>
                ))}
            </select>
            <div className="segments">
              <button
                aria-pressed={mode === "outcome"}
                onClick={() => setMode("outcome")}
              >
                Outcome
              </button>
              <button
                aria-pressed={mode === "slice"}
                onClick={() => setMode("slice")}
              >
                Slice
              </button>
            </div>
          </div>
          <Scatter
            large
            doc={doc}
            mode={mode}
            selected={sample}
            choose={setSample}
            active={group === "all" ? undefined : Number(group)}
          />
          <div className="row sample-nav">
            <Crosshair size={16} />
            <label htmlFor="map-id">Select sample</label>
            <select
              id="map-id"
              value={sample.id}
              onChange={(e) =>
                setSample(points.find((r) => r.id === e.target.value)!)
              }
            >
              {points.map((row) => (
                <option key={row.id} value={row.id}>
                  {row.id} · {sliceId(row.group)} ·{" "}
                  {row.correct ? "Correct" : "Error"}
                </option>
              ))}
            </select>
          </div>
        </section>
        <section className="panel">
          <h2>Sample details</h2>
          <Details row={sample} doc={doc} onSlice={nav.openSlice} />
        </section>
      </div>
    </>
  );
}

export function Inspector({
  nav,
  initial,
}: {
  nav: Navigation;
  initial: number | undefined;
}) {
  const { doc } = nav;
  const [slice, setSlice] = useState(
    initial === undefined ? "all" : String(initial),
  );
  const [category, setCategory] = useState("all");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const filtered = useMemo(
    () =>
      doc.samples.filter(
        (s) =>
          (category === "all" || s.correct === (category === "correct")) &&
          (slice === "all" || s.group === Number(slice)) &&
          (s.id + " " + (s.metadata.input ?? ""))
            .toLowerCase()
            .includes(query.trim().toLowerCase()),
      ),
    [doc, category, slice, query],
  );
  const size = 12;
  const clear = () => {
    setSlice("all");
    setQuery("");
    setCategory("all");
    setPage(0);
  };
  return (
    <>
      <PageTitle
        name="Sample inspector"
        desc="Confirmation inputs, predictions and calibrated confidence"
      />
      <section className="panel flush">
        <div className="toolbar in-panel">
          <label className="search">
            <Search size={15} />
            <input
              aria-label="Search sample ID or input"
              placeholder="Search ID or input"
              value={query}
              onChange={(e) => {
                setPage(0);
                setQuery(e.target.value);
              }}
            />
          </label>
          <div className="row wrap">
            <select
              aria-label="Filter slice"
              value={slice}
              onChange={(e) => {
                setPage(0);
                setSlice(e.target.value);
              }}
            >
              <option value="all">All slices</option>
              {doc.slices.map((s) => (
                <option key={s.group} value={s.group}>
                  {sliceId(s.group)}
                </option>
              ))}
            </select>
            <select
              aria-label="Outcome"
              value={category}
              onChange={(e) => {
                setPage(0);
                setCategory(e.target.value);
              }}
            >
              <option value="all">All predictions</option>
              <option value="errors">Errors only</option>
              <option value="correct">Correct only</option>
            </select>
            <span className="muted">{number(filtered.length)} rows</span>
          </div>
        </div>
        {filtered.length === 0 ? (
          <Empty
            title="No samples match"
            body="Broaden the search or remove the filters."
          >
            <button className="button secondary" onClick={clear}>
              Reset filters
            </button>
          </Empty>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Sample ID</th>
                  <th>Input</th>
                  <th>Slice</th>
                  <th>Truth</th>
                  <th>Predicted</th>
                  <th>Confidence</th>
                  <th>Entropy</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {filtered.slice(page * size, page * size + size).map((r) => (
                  <tr key={r.id}>
                    <td>
                      <button
                        className="text-button mono"
                        onClick={() => nav.openSample(r)}
                      >
                        {r.id} <ArrowUpRight size={13} />
                      </button>
                    </td>
                    <td>
                      <InputPreview row={r} compact />
                    </td>
                    <td>{sliceId(r.group)}</td>
                    <td>{doc.class_names[r.label]}</td>
                    <td>{doc.class_names[r.prediction]}</td>
                    <td>{pct(r.confidence)}</td>
                    <td>{r.entropy.toFixed(3)}</td>
                    <td className={r.correct ? "correct" : "incorrect"}>
                      {r.correct ? "Correct" : "Error"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <Pager
          page={page}
          setPage={setPage}
          total={filtered.length}
          size={size}
        />
      </section>
    </>
  );
}
