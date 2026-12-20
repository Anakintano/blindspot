import { useEffect, useRef, useState } from "react";
import {
  ChartNoAxesCombined,
  ChevronRight,
  CircleDot,
  FileChartColumn,
  GitCompare,
  Layers3,
  LayoutDashboard,
  Menu,
  Monitor,
  Moon,
  Plus,
  ScanSearch,
  ScatterChart,
  Sun,
  Target,
  X,
} from "lucide-react";
import {
  api,
  endpoint,
  message,
  post,
  runJob,
  sliceId,
  type Queue,
  type Result,
  type Run,
  type Sample,
  type Slice,
} from "./api";
import { Details, Dialog, Empty, ErrorMessage, RunSelect } from "./ui";
import {
  Overview,
  Discovery,
  Explorer,
  Inspector,
  SliceDetails,
  type Navigation,
} from "./diagnosis";
import { Acquisition, Calibration, CompareRuns, Reports } from "./actions";
import { ImportDialog } from "./Import";

const sections = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Failure slices", icon: Layers3 },
  { name: "Embeddings", icon: ScatterChart },
  { name: "Samples", icon: ScanSearch },
  { name: "Calibration", icon: ChartNoAxesCombined },
  { name: "Active learning", icon: Target },
  { name: "Compare models", icon: GitCompare },
  { name: "Reports", icon: FileChartColumn },
] as const;
type Page = (typeof sections)[number]["name"];
type Modal =
  | { type: "import" }
  | { type: "sample"; row: Sample }
  | { type: "slice"; slice: Slice };
const initial = () => localStorage.getItem("blindspot-theme") === "dark";

export function App() {
  const [page, setPage] = useState<Page>("Overview");
  const [dark, setDark] = useState(initial);
  const [runs, setRuns] = useState<Run[]>([]);
  const [active, setActive] = useState("");
  const [doc, setDoc] = useState<Result>();
  const [loading, setLoading] = useState("Opening workspace…");
  const [error, setError] = useState("");
  const [modal, setModal] = useState<Modal | null>(null);
  const [sidebar, setSidebar] = useState(false);
  const [filter, setFilter] = useState<number>();
  const nonce = useRef(0);
  const main = useRef<HTMLElement>(null);
  const menu = useRef<HTMLButtonElement>(null);
  const drawer = useRef<HTMLElement>(null);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("blindspot-theme", dark ? "dark" : "light");
  }, [dark]);
  useEffect(() => {
    const target = drawer.current!;
    const outside = main.current!;
    if (!sidebar) return;
    const button = menu.current!;
    const close = () => {
      setSidebar(false);
      button.focus();
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    outside.inert = true;
    target.querySelector("button")?.focus();
    document.addEventListener("keydown", escape);
    const wide = window.matchMedia("(min-width: 901px)");
    wide.addEventListener("change", close);
    return () => {
      document.removeEventListener("keydown", escape);
      wide.removeEventListener("change", close);
      outside.inert = false;
    };
  }, [sidebar]);
  async function refresh(requested?: string) {
    const id = ++nonce.current;
    setError("");
    setDoc(undefined);
    setLoading("Opening workspace…");
    try {
      const entries = await api<Run[]>("/api/runs");
      if (id !== nonce.current) return;
      setRuns(entries);
      const saved = localStorage.getItem("blindspot-id");
      const run =
        entries.find((r) => r.run_id === requested) ??
        entries.find((r) => r.run_id === saved) ??
        entries.find(
          (r) => r.stage === "validated" && r.run_id !== "sensor-cropped",
        ) ??
        entries[0];
      setActive(run?.run_id ?? "");
      if (run?.stage === "validated") {
        setLoading("Reading audit…");
        const result = await api<Result>(endpoint(run.run_id) + "/result");
        if (id === nonce.current) {
          setDoc(result);
          localStorage.setItem("blindspot-id", run.run_id);
        }
      }
    } catch (e) {
      if (id === nonce.current) setError(message(e));
    } finally {
      if (id === nonce.current) setLoading("");
    }
  }
  useEffect(() => {
    void refresh();
  }, []);
  function navigate(name: Page, group?: number) {
    setSidebar(false);
    setModal(null);
    setPage(name);
    setFilter(group);
    window.scrollTo({ top: 0 });
    requestAnimationFrame(() => main.current?.querySelector("h1")?.focus());
  }
  function activate(id: string) {
    navigate("Overview");
    void refresh(id);
  }
  async function loadDemo() {
    setLoading("Computing synthetic audits…");
    try {
      const r = await post<{ runs: string[] }>("/api/demo");
      activate(r.runs[0]);
    } catch (e) {
      setError(message(e));
      setLoading("");
    }
  }
  async function resume() {
    try {
      setError("");
      setLoading("Submitting audit…");
      await runJob(active, setLoading);
      activate(active);
    } catch (e) {
      setError(message(e));
      setLoading("");
    }
  }
  const record = runs.find((r) => r.run_id === active);
  const themeButton = (
    <button
      className="icon"
      onClick={() => setDark((v) => !v)}
      aria-label={dark ? "Use light theme" : "Use dark theme"}
    >
      {dark ? <Sun size={18} /> : <Moon size={17} />}
    </button>
  );
  const nav: Navigation | undefined = doc
    ? {
        doc,
        openSlice: (s) => setModal({ type: "slice", slice: s }),
        openSample: (row) => setModal({ type: "sample", row }),
        inspect: (g) => navigate("Samples", g),
        explore: () => navigate("Embeddings"),
        slices: () => navigate("Failure slices"),
      }
    : undefined;
  function update(q: Queue) {
    setDoc((old) => (old && old.run_id === active ? { ...old, ...q } : old));
  }
  const close = () => setModal(null);
  return (
    <div className={"shell" + (sidebar ? " drawer-open" : "")}>
      <a className="skip" href="#content">
        Skip to results
      </a>
      {sidebar && (
        <button
          className="scrim"
          aria-label="Dismiss navigation"
          onClick={() => setSidebar(false)}
        />
      )}
      <aside ref={drawer} id="sidebar">
        <div className="brand">
          <img src="/mark.svg" alt="" width="30" height="30" />
          Blindspot
          <button
            className="icon mobile"
            onClick={() => {
              setSidebar(false);
              menu.current?.focus();
            }}
            aria-label="Close navigation"
          >
            <X size={18} />
          </button>
        </div>
        <nav aria-label="Main">
          {[sections.slice(0, 5), sections.slice(5)].map((part, i) => (
            <div key={i} className="nav-group">
              <span>{i === 0 ? "Analysis" : "Improve & share"}</span>
              {part.map((item) => (
                <button
                  key={item.name}
                  disabled={!doc}
                  aria-current={page === item.name ? "page" : undefined}
                  onClick={() => navigate(item.name)}
                >
                  <item.icon size={17} strokeWidth={1.8} />
                  {item.name}
                  {item.name === "Failure slices" && doc && (
                    <small>{doc.counts.candidates}</small>
                  )}
                </button>
              ))}
            </div>
          ))}
        </nav>
        <div className="nav-bottom">
          <div className="row">
            <Monitor size={16} />
            <div>
              <b>Local workspace</b>
              <small>Stored on this device</small>
            </div>
          </div>
        </div>
      </aside>
      <div className="work">
        <header className="topbar">
          <div className="row crumb">
            <button
              ref={menu}
              aria-expanded={sidebar}
              aria-controls="sidebar"
              aria-label="Open navigation"
              className="mobile icon"
              onClick={() => setSidebar(true)}
            >
              <Menu size={20} />
            </button>
            <span className="project">{record?.project ?? "Workspace"}</span>
            <ChevronRight className="crumb-chevron" size={14} />
            {runs.length ? (
              <RunSelect
                runs={runs}
                value={active}
                change={activate}
                label="Active run"
              />
            ) : (
              <span>Audits</span>
            )}
          </div>
          <div className="row">
            {themeButton}
            <button
              className="button primary new"
              aria-label="New audit"
              onClick={() => setModal({ type: "import" })}
            >
              <Plus size={16} />
              <span>New audit</span>
            </button>
          </div>
        </header>
        <main ref={main} id="content">
          {error && (
            <ErrorMessage
              text={error}
              action={
                <button className="text-button" onClick={() => refresh(active)}>
                  Retry
                </button>
              }
            />
          )}
          {loading ? (
            <div className="working" role="status">
              <CircleDot size={18} />
              {loading}
            </div>
          ) : !doc || !nav || !record ? (
            <section className="panel">
              {record ? (
                <Empty
                  title="Audit awaiting confirmation"
                  body={
                    "This run is " +
                    record.stage +
                    ". Continue with the stored inputs."
                  }
                >
                  <button className="button primary" onClick={resume}>
                    Run audit
                  </button>
                </Empty>
              ) : (
                <Empty
                  title="Start a local audit"
                  body="Import model outputs or inspect two classifiers on a synthetic image dataset."
                >
                  <div className="row wrap">
                    <button
                      className="button primary"
                      onClick={() => setModal({ type: "import" })}
                    >
                      Import predictions
                    </button>
                    <button className="button secondary" onClick={loadDemo}>
                      Load synthetic demo
                    </button>
                  </div>
                </Empty>
              )}
            </section>
          ) : (
            <div className="page" key={doc.run_id + "-" + page + "-" + filter}>
              {page === "Overview" && <Overview nav={nav} />}
              {page === "Failure slices" && <Discovery nav={nav} />}
              {page === "Embeddings" && <Explorer nav={nav} />}
              {page === "Samples" && <Inspector nav={nav} initial={filter} />}
              {page === "Calibration" && <Calibration doc={doc} />}
              {page === "Active learning" && (
                <Acquisition doc={doc} run={record} update={update} />
              )}
              {page === "Compare models" && (
                <CompareRuns doc={doc} runs={runs} />
              )}
              {page === "Reports" && <Reports doc={doc} />}
            </div>
          )}
        </main>
      </div>
      {modal?.type === "import" && (
        <ImportDialog close={close} done={activate} />
      )}
      {modal?.type === "sample" && doc && nav && (
        <Dialog key="sample" title="Sample details" close={close}>
          <Details row={modal.row} doc={doc} onSlice={nav.openSlice} />
        </Dialog>
      )}
      {modal?.type === "slice" && nav && (
        <Dialog
          key="slice"
          title={"Failure slice · " + sliceId(modal.slice.group)}
          close={close}
        >
          <SliceDetails nav={nav} slice={modal.slice} />
        </Dialog>
      )}
    </div>
  );
}
