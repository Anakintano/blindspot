"""Local SQLite run registry and integrity-checked, immutable numeric inputs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .artifacts import DEFAULT_LIMITS, Limits, read_batches
from .config import Settings, identifier
from .core import Batch, valid_text
from .files import check_file
from .sdk import Audit, Auditor, Progress

Doc = dict[str, Any]
STAGES = ("imported", "prepared", "discovered", "validated")


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _pack(doc: Doc) -> bytes:
    return zlib.compress(json.dumps(doc, allow_nan=False, separators=(",", ":")).encode(), level=3)


def _audit(
    data: dict[str, Batch], settings: Settings, stage: str, progress: Progress | None
) -> Audit:
    options = settings.auditor_options()
    if "dataset" in data:
        auditor = Auditor(dataset=data["dataset"], progress=progress, **options)
    else:
        auditor = Auditor.from_partitions(
            data["discovery"],
            data["confirmation"],
            calibration=data.get("calibration"),
            progress=progress,
            **options,
        )
    return auditor.run(stage=stage)


class Store:
    """A private workspace with immutable run IDs. Writes commit only after verification."""

    def __init__(self, root: str | Path = ".blindspot", limits: Limits = DEFAULT_LIMITS):
        self.root = Path(root).resolve()
        self.root.mkdir(exist_ok=True, parents=True, mode=0o700)
        self.limits = limits
        self.db = self.root / "registry.sqlite3"
        with self.connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS projects(
              project TEXT PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS runs(
              run_id TEXT PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(project),
              settings TEXT NOT NULL, digest TEXT NOT NULL, pool_size INTEGER NOT NULL,
              stage TEXT NOT NULL, summary TEXT, artifact BLOB,
              created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
            """)
        self.db.chmod(0o600)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        check_file(self.db)
        con = sqlite3.connect(self.db, timeout=15)
        con.row_factory = sqlite3.Row
        try:
            with con:
                con.execute("PRAGMA foreign_keys=ON")
                yield con
        finally:
            con.close()

    def create_project(self, project: str, name: str, *, exist_ok: bool = False) -> None:
        identifier(project)
        if not valid_text(name) or len(name) > 160:
            raise ValueError("project name must contain 1–160 characters")
        sql = "INSERT OR IGNORE" if exist_ok else "INSERT"
        with self.connect() as con:
            try:
                con.execute(sql + " INTO projects(project,name) VALUES (?,?)", (project, name))
            except sqlite3.IntegrityError as exc:
                raise ValueError("project already exists") from exc

    def projects(self) -> list[Doc]:
        with self.connect() as con:
            return [dict(row) for row in con.execute("SELECT * FROM projects ORDER BY project")]

    def input_path(self, run_id: str) -> Path:
        path = self.root / (identifier(run_id) + ".npz")
        if path.is_symlink():
            raise ValueError("symlinks are not allowed in the run store")
        return path

    def register(self, project: str, run_id: str, path: Path, settings: Settings) -> Doc:
        identifier(project)
        dest = self.input_path(run_id)
        if not path.is_file() or path.stat().st_size > self.limits.upload_mib * 1024**2:
            raise ValueError("input missing or exceeds upload limit")
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            shutil.copyfile(path, pending)
            data = read_batches(pending, self.limits)
            batch = data.get("dataset") or data["discovery"]
            if (
                settings.class_names is not None
                and len(settings.class_names) != batch.probabilities.shape[1]
            ):
                raise ValueError("class_names and class count disagree")
            pool_size = len(data["pool"]) if "pool" in data else 0
            digest = _digest(pending)
            with self.connect() as con:
                con.execute("BEGIN IMMEDIATE")
                if (
                    dest.exists()
                    or con.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone()
                ):
                    raise ValueError("run ID already exists, choose a new ID")
                if not con.execute("SELECT 1 FROM projects WHERE project=?", (project,)).fetchone():
                    raise KeyError("unknown project")
                con.execute(
                    "INSERT INTO runs(run_id,project,settings,digest,pool_size,stage) VALUES(?,?,?,?,?,?)",
                    (run_id, project, json.dumps(asdict(settings)), digest, pool_size, "imported"),
                )
                os.replace(pending, dest)
        finally:
            pending.unlink(missing_ok=True)
        return self.get(run_id)

    @staticmethod
    def _row(row: sqlite3.Row) -> Doc:
        record = dict(row)
        record["settings"] = json.loads(record["settings"])
        record["summary"] = json.loads(record["summary"]) if record["summary"] else None
        return record

    def list_runs(self) -> list[Doc]:
        with self.connect() as con:
            query = "SELECT run_id,project,settings,digest,pool_size,stage,summary,created FROM runs ORDER BY created DESC,run_id"
            return [self._row(row) for row in con.execute(query)]

    def get(self, run_id: str) -> Doc:
        with self.connect() as con:
            row = con.execute(
                "SELECT run_id,project,settings,digest,pool_size,stage,summary,created FROM runs WHERE run_id=?",
                (identifier(run_id),),
            ).fetchone()
        if row is None:
            raise KeyError("unknown run")
        return self._row(row)

    def snapshot(self, run_id: str) -> Doc:
        with self.connect() as con:
            row = con.execute(
                "SELECT artifact FROM runs WHERE run_id=?", (identifier(run_id),)
            ).fetchone()
        if row is None:
            raise KeyError("unknown run")
        if row[0] is None:
            raise ValueError("validate this audit before inspecting its report")
        return json.loads(zlib.decompress(row[0]))

    def inputs(self, run_id: str) -> dict[str, Batch]:
        record = self.get(run_id)
        path = self.input_path(run_id)
        if not path.is_file() or _digest(path) != record["digest"]:
            raise ValueError("numeric input integrity check failed")
        return read_batches(path, self.limits)

    def process(
        self, run_id: str, stage: str = "validated", progress: Progress | None = None
    ) -> Doc:
        """Recompute the specified stage, never replacing a completed report with a partial run."""
        if stage not in STAGES[1:]:
            raise ValueError("invalid stage")
        record = self.get(run_id)
        data = self.inputs(run_id)
        audit = _audit(data, Settings.parse(record["settings"]), stage, progress)
        doc = None
        summary: Doc = {
            "discovery": len(audit.discovery),
            "confirmation": len(audit.confirmation),
            "temperature": audit.temperature,
        }
        if audit.discoverer is not None:
            summary["diagnostics"] = audit.discoverer.diagnostics()
            summary["diagnostics"].pop("objective", None)
        if stage == "validated":
            doc = audit.snapshot()
            doc.update(run_id=run_id, project=record["project"], input_sha256=record["digest"])
            summary.update(doc["counts"], **doc["metrics"])
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            current = con.execute("SELECT stage FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
            if STAGES.index(stage) > STAGES.index(current):
                con.execute(
                    "UPDATE runs SET stage=?,summary=?,artifact=? WHERE run_id=?",
                    (
                        stage,
                        json.dumps(summary, allow_nan=False),
                        _pack(doc) if doc else None,
                        run_id,
                    ),
                )
        return self.get(run_id)

    def recommend(self, run_id: str, budget: int, strategy: str) -> list[Doc]:
        doc = self.snapshot(run_id)
        record = self.get(run_id)
        data = self.inputs(run_id)
        if "pool" not in data:
            raise ValueError("no unlabeled pool was imported for this run")
        audit = _audit(data, Settings.parse(record["settings"]), "validated", None)
        groups = (
            audit.discover_slices()
            .membership(audit.confirmation.embeddings, audit.confirmation.probabilities)
            .argmax(1)
        )
        if groups.tolist() != [r["group"] for r in doc["samples"]]:
            raise ValueError("recomputed assignments changed, create a fresh audit")
        rows = audit.recommend_samples(
            data["pool"], budget, strategy=strategy, anchors=data.get("anchors")
        )
        doc.update(queue=rows, queue_info=audit.queue_info)
        with self.connect() as con:
            con.execute("UPDATE runs SET artifact=? WHERE run_id=?", (_pack(doc), run_id))
        return rows
