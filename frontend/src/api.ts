export type Project = { project: string; name: string };
export type Run = {
  run_id: string;
  project: string;
  created: string;
  pool_size: number;
  settings: {
    model_name: string;
    dataset_name: string;
    task: string;
    seed: number;
  };
  stage: "imported" | "prepared" | "discovered" | "validated";
};
export type Status = "confirmed" | "unconfirmed" | "insufficient";
export type Slice = {
  group: number;
  status: Status;
  n: number;
  errors: number;
  description: string;
  error_rate: number | null;
  ci: [number, number] | null;
  baseline: number;
  complement: number | null;
  difference: number | null;
  difference_ci: [number, number] | null;
  vs_overall: number | null;
  p_value: number;
  adjusted_p: number;
  examples: string[];
  discovery_n: number;
  associations: {
    field: string;
    value: string;
    share: number;
    baseline: number;
  }[];
};
export type Meta = Record<string, string | number | boolean | null>;
export type Observation = {
  id: string;
  prediction: number;
  confidence: number;
  entropy: number;
  metadata: Meta;
  group: number;
  membership: number;
};
export type Sample = Observation & {
  label: number;
  correct: boolean;
  margin: number;
  loss: number;
  x: number;
  y: number;
  probabilities: number[];
};
export type Picked = Observation & { rank: number; score: number };
export type Metrics = {
  accuracy: number;
  ece: number;
  nll: number;
  brier: number;
  worst_supported_slice: number | null;
};
export type Resource = {
  audit_seconds: number;
  process_peak_mib: number | null;
};
export type Bin = {
  low: number;
  high: number;
  n: number;
  accuracy: number | null;
  confidence: number | null;
};
export type Queue = {
  queue: Picked[];
  queue_info: {
    budget: number;
    strategy: string;
    anchors: number;
    pool: number;
  } | null;
};
export type Result = Queue & {
  run_id: string;
  project: string;
  model_name: string;
  dataset_name: string;
  task: string;
  seed: number;
  input_sha256: string;
  metrics: Metrics;
  resources: Resource;
  slices: Slice[];
  samples: Sample[];
  class_names: string[];
  counts: {
    calibration: number;
    discovery: number;
    confirmation: number;
    confirmed: number;
    candidates: number;
    errors: number;
  };
  diagnostics: {
    method: string;
    dimensions: number;
    converged: boolean | null;
    errors_only_fallback: boolean;
    objective: number[] | null;
  };
  config: {
    k: number;
    dimensions: number | null;
    error_weight: number;
    variance_floor: number;
    min_support: number;
    alpha: number;
    bootstrap: number;
    max_iter: number;
  };
  calibration: {
    temperature: number;
    fitted: boolean;
    before: Metrics;
    after: Metrics;
    reliability_before: Bin[];
    reliability_after: Bin[];
  };
};
export type Comparison = {
  before: Metrics & Resource;
  after: Metrics & Resource;
  reference: string;
  current: string;
  n: number;
  groups: {
    group: number;
    n: number;
    before: number;
    after: number;
    delta: number;
    regression: boolean;
  }[];
};
export type Job = {
  id: string;
  state: "queued" | "running" | "succeeded" | "failed";
  stage: string;
  run_id: string;
};

export const number = (v: number) => v.toLocaleString("en-US");
export const pct = (v: number | null | undefined, digits = 1) =>
  v == null ? "—" : (100 * v).toFixed(digits) + "%";
export const diff = (n: number | null) =>
  n === null ? "—" : (n > 0 ? "+" : "") + (n * 100).toFixed(1) + " pp";
export const sliceId = (g: number) => "S" + String(g + 1).padStart(2, "0");
export const interval = (v: [number, number] | null) =>
  v ? pct(v[0]) + "–" + pct(v[1]) : "—";
export const formatP = (v: number) => (v < 0.001 ? "<0.001" : v.toFixed(3));
export const endpoint = (id: string) => "/api/runs/" + encodeURIComponent(id);
export const message = (e: unknown) =>
  e instanceof Error ? e.message : "The operation failed. Please try again.";

export async function api<T>(url: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: { "X-Blindspot": "1", ...init.headers },
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(
      typeof detail === "string"
        ? detail
        : detail?.[0]?.msg ||
            "Request failed (" + res.status + "). Check the local service.",
    );
  }
  return res.json() as Promise<T>;
}
export function post<T>(url: string, body?: unknown): Promise<T> {
  return api<T>(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
}
export async function runJob(id: string, progress: (stage: string) => void) {
  let job = await post<Job>(endpoint(id) + "/audit");
  while (job.state === "queued" || job.state === "running") {
    progress("Audit · " + job.stage);
    await new Promise((resolve) => setTimeout(resolve, 300));
    job = await api<Job>("/api/jobs/" + job.id);
  }
  if (job.state !== "succeeded") throw new Error(job.stage);
}

export const strategies: Record<string, string> = {
  failure: "Failure-aware",
  entropy: "Predictive entropy",
  margin: "Smallest margin",
  hybrid: "Entropy + diversity + coverage",
  coreset: "Core-set",
  diversity: "Diversity",
  badge: "BADGE",
  random: "Random",
};
