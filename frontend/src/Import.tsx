import { useEffect, useState } from "react";
import { ArrowRight, FileUp } from "lucide-react";
import { api, message, post, runJob, type Project, type Run } from "./api";
import { Dialog, ErrorMessage } from "./ui";

export function ImportDialog({
  close,
  done,
}: {
  close: () => void;
  done: (id: string) => void;
}) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState("");
  const [error, setError] = useState("");
  const [progress, setProgress] = useState("");
  const [filename, setFilename] = useState("");
  useEffect(() => {
    api<Project[]>("/api/projects")
      .then((entries) => {
        setProjects(entries);
        setProject(entries[0]?.project ?? "");
      })
      .catch((e) => setError(message(e)));
  }, []);
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError("");
    const values = new FormData(e.currentTarget);
    const id = String(values.get("run_id"));
    const projectId = project || String(values.get("new_project"));
    const settings = {
      model_name: values.get("model"),
      dataset_name: values.get("dataset"),
      task: values.get("task"),
      seed: Number(values.get("seed")),
      slices: { k: Number(values.get("k")) },
      class_names: String(values.get("classes")).trim()
        ? String(values.get("classes"))
            .split(",")
            .map((s) => s.trim())
        : null,
    };
    const form = new FormData();
    form.append("settings", JSON.stringify(settings));
    form.append("file", values.get("file")!);
    try {
      setProgress("Validating inputs…");
      if (!project) {
        const created = await post<Project>("/api/projects", {
          project: projectId,
          name: projectId,
        });
        setProjects((old) => [created, ...old]);
        setProject(created.project);
      }
      await api<Run>(
        "/api/projects/" +
          encodeURIComponent(projectId) +
          "/runs/" +
          encodeURIComponent(id),
        { method: "POST", body: form },
      );
      await runJob(id, setProgress);
      done(id);
    } catch (err) {
      setError(message(err));
      setProgress("");
    }
  }
  const pattern = "[A-Za-z0-9][A-Za-z0-9_\\-]{0,63}";
  return (
    <Dialog title="Import predictions" close={close}>
      <form className="stack import-form" onSubmit={submit}>
        <p className="muted">
          Use a numeric NPZ archive. Processing and storage stay on this
          computer. No executable models.
        </p>
        <fieldset disabled={!!progress}>
          <label className="upload">
            <FileUp size={21} />
            <b>{filename || "Choose a .npz file"}</b>
            <input
              required
              type="file"
              name="file"
              accept=".npz"
              aria-label="Prediction archive"
              onChange={(e) => setFilename(e.target.files?.[0]?.name ?? "")}
            />
          </label>
          <details>
            <summary>Required arrays</summary>
            <p>
              Use Unicode ids, 2D embeddings, integer labels and either logits
              or probabilities. Optional pool_ids, pool_embeddings and
              pool_probabilities enable recommendations. The SDK also supports
              explicit partitions.
            </p>
          </details>
          <label>
            Project
            <select
              value={project}
              onChange={(e) => setProject(e.target.value)}
            >
              {projects.map((p) => (
                <option value={p.project} key={p.project}>
                  {p.name}
                </option>
              ))}
              <option value="">Create a project</option>
            </select>
          </label>
          {!project && (
            <label>
              New project ID
              <input
                name="new_project"
                pattern={pattern}
                required
                placeholder="vision-lab"
              />
            </label>
          )}
          <label>
            Unique run ID
            <input
              name="run_id"
              pattern={pattern}
              required
              placeholder="experiment-01"
              title="Letters, digits, dashes and underscores. Start with a letter or digit."
            />
          </label>
          <div className="form-grid">
            <label>
              Model name
              <input
                name="model"
                required
                maxLength={160}
                placeholder="ResNet-18"
              />
            </label>
            <label>
              Dataset name
              <input
                name="dataset"
                required
                maxLength={160}
                placeholder="Validation set"
              />
            </label>
          </div>
          <label>
            Task
            <select name="task">
              <option value="image_classification">Image classification</option>
              <option value="text_classification">Text classification</option>
            </select>
          </label>
          <label>
            Class names (optional)
            <input
              name="classes"
              placeholder="Comma-separated in column order"
            />
          </label>
          <div className="form-grid">
            <label>
              Candidate slices
              <input
                type="number"
                name="k"
                min="2"
                max="64"
                defaultValue="8"
                required
              />
            </label>
            <label>
              Seed
              <input
                type="number"
                name="seed"
                min="0"
                max="2147483647"
                defaultValue="17"
                required
              />
            </label>
          </div>
        </fieldset>
        {error && <ErrorMessage text={error} />}
        {progress && <span role="status">{progress}</span>}
        <button className="button primary" disabled={!!progress}>
          {progress ? "Working…" : "Import and run audit"}
          <ArrowRight size={16} />
        </button>
      </form>
    </Dialog>
  );
}
