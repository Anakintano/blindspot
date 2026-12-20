import { useEffect, useRef, type ReactNode } from "react";
import {
  AlertCircle,
  ArrowUpRight,
  Check,
  ChevronLeft,
  ChevronRight,
  CircleDashed,
  Download,
  FileQuestion,
  Focus,
  Minus,
  X,
} from "lucide-react";
import {
  endpoint,
  number,
  pct,
  sliceId,
  type Run,
  type Slice,
  type Result,
  type Observation,
  type Status,
} from "./api";

export function Empty({
  title,
  body,
  children,
}: {
  title: string;
  body: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <FileQuestion size={29} />
      <h2>{title}</h2>
      <p>{body}</p>
      {children}
    </div>
  );
}

export function ErrorMessage({
  text,
  action,
}: {
  text: string;
  action?: ReactNode;
}) {
  return (
    <div className="alert" role="alert">
      <AlertCircle size={17} />
      <span>{text}</span>
      {action}
    </div>
  );
}

export function Dialog({
  title,
  close,
  children,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    const old = document.activeElement;
    dialog.showModal();
    return () => {
      dialog.close();
      if (old instanceof HTMLElement) old.focus();
    };
  }, []);
  return (
    <dialog
      ref={ref}
      aria-labelledby="modal-title"
      onCancel={close}
      onClick={(event) => {
        if (event.target === event.currentTarget) close();
      }}
    >
      <div className="modal-body">
        <div className="row between">
          <h2 id="modal-title">{title}</h2>
          <button className="icon" aria-label="Close dialog" onClick={close}>
            <X size={19} />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}

export function StatusPill({ status }: { status: Status }) {
  const Icon =
    status === "confirmed"
      ? Check
      : status === "unconfirmed"
        ? Minus
        : CircleDashed;
  return (
    <span className={"pill " + status}>
      <Icon size={13} />
      {status === "insufficient"
        ? "Low support"
        : status === "confirmed"
          ? "Confirmed"
          : "Unconfirmed"}
    </span>
  );
}

export function PageTitle({
  name,
  desc,
  children,
}: {
  name: string;
  desc?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="page-title">
      <div>
        <h1 tabIndex={-1}>{name}</h1>
        {desc && <div className="sub">{desc}</div>}
      </div>
      {children}
    </div>
  );
}

export function ReportLink({
  doc,
  format = "html",
  label = "Export report",
}: {
  doc: Result;
  format?: "html" | "json";
  label?: string;
}) {
  return (
    <a
      className="button secondary"
      href={endpoint(doc.run_id) + "/report." + format}
      download
    >
      <Download size={16} />
      {label}
    </a>
  );
}

export function InputPreview({
  row,
  compact = false,
}: {
  row: Observation;
  compact?: boolean;
}) {
  const image = row.metadata.image;
  const text = row.metadata.input;
  const hasImage =
    typeof image === "string" &&
    /^data:image\/(png|jpeg|webp);base64,[\w+/=]+$/.test(image);
  if (hasImage)
    return (
      <img
        src={image}
        alt={"Input " + row.id}
        className={compact ? "thumbnail" : "input-image"}
      />
    );
  if (typeof text === "string" && text.trim())
    return <span className={compact ? "snippet" : "input-text"}>{text}</span>;
  return compact ? (
    <Focus size={18} />
  ) : (
    <div className="muted placeholder">
      No preview supplied. Match the ID to your local input.
    </div>
  );
}

export function Details({
  row,
  doc,
  onSlice,
}: {
  row: Observation;
  doc: Result;
  onSlice?: (s: Slice) => void;
}) {
  const slice = doc.slices[row.group];
  const label = "label" in row ? doc.class_names[Number(row.label)] : null;
  const meta = Object.entries(row.metadata).filter(
    ([key]) => key !== "image" && key !== "input",
  );
  return (
    <div className="sample-details">
      <div className="row between">
        <code className="break">{row.id}</code>
        {label != null && (
          <span
            className={
              label === doc.class_names[row.prediction]
                ? "correct"
                : "incorrect"
            }
          >
            {label === doc.class_names[row.prediction] ? "Correct" : "Error"}
          </span>
        )}
      </div>
      <InputPreview row={row} />
      <dl>
        {label != null && (
          <>
            <dt>Ground truth</dt>
            <dd>{label}</dd>
          </>
        )}
        <dt>Prediction</dt>
        <dd>{doc.class_names[row.prediction]}</dd>
        <dt>Confidence</dt>
        <dd>{pct(row.confidence, 2)}</dd>
        <dt>Entropy</dt>
        <dd>{row.entropy.toFixed(3)} nats</dd>
        <dt>Membership</dt>
        <dd>
          {pct(row.membership)} · {sliceId(row.group)}
        </dd>
        {meta.map(([k, v]) => (
          <div className="pair" key={k}>
            <dt>{k}</dt>
            <dd>{String(v ?? "—")}</dd>
          </div>
        ))}
      </dl>
      {onSlice && (
        <button className="text-button" onClick={() => onSlice(slice)}>
          Open slice {sliceId(row.group)} <ArrowUpRight size={15} />
        </button>
      )}
    </div>
  );
}

export function Pager({
  page,
  setPage,
  total,
  size,
}: {
  page: number;
  setPage: (page: number) => void;
  total: number;
  size: number;
}) {
  if (total <= size) return null;
  return (
    <div className="row between pager">
      <span>
        {number(page * size + 1)}–{number(Math.min(total, (page + 1) * size))}{" "}
        of {number(total)}
      </span>
      <div className="row">
        <button
          className="icon secondary"
          onClick={() => setPage(page - 1)}
          aria-label="Previous page"
          disabled={page === 0}
        >
          <ChevronLeft size={16} />
        </button>
        <button
          className="icon secondary"
          onClick={() => setPage(page + 1)}
          aria-label="Next page"
          disabled={(page + 1) * size >= total}
        >
          <ChevronRight size={16} />
        </button>
      </div>
    </div>
  );
}

export function RunSelect({
  runs,
  value,
  change,
  label,
}: {
  runs: Run[];
  value: string;
  change: (id: string) => void;
  label: string;
}) {
  return (
    <select
      aria-label={label}
      value={value}
      onChange={(e) => change(e.target.value)}
    >
      {runs.map((r) => (
        <option key={r.run_id} value={r.run_id}>
          {r.settings.model_name} · {r.run_id}
          {r.stage !== "validated" ? " (pending)" : ""}
        </option>
      ))}
    </select>
  );
}
