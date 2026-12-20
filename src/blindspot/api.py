"""Single-user loopback API. All inference and storage are local."""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .cli import seed_demo
from .config import Settings
from .reporting import queue_csv, render_html
from .sdk import compare
from .storage import Store

Doc = dict[str, Any]
log = logging.getLogger("blindspot.api")


class Project(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    name: str = Field(min_length=1, max_length=160)


class RequestQueue(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    budget: int = Field(ge=1, le=5000)
    strategy: str = "failure"


class Jobs:
    """A bounded local worker. Audit artifacts persist, transient job progress does not."""

    def __init__(self, store: Store):
        self.store = store
        self.lock = threading.Lock()
        self.heavy = threading.Lock()
        self.records: dict[str, Doc] = {}
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audit")

    def submit(self, run_id: str) -> Doc:
        self.store.get(run_id)
        with self.lock:
            active = [r for r in self.records.values() if r["state"] in ("running", "queued")]
            for record in active:
                if record["run_id"] == run_id:
                    return record.copy()
            if len(active) >= 8:
                raise HTTPException(
                    429, "Eight audits are already pending. Try again after one finishes."
                )
            if len(self.records) >= 128:
                expired = next(
                    k for k, r in self.records.items() if r["state"] in ("succeeded", "failed")
                )
                del self.records[expired]
            job = uuid4().hex
            self.records[job] = {"id": job, "run_id": run_id, "state": "queued", "stage": "waiting"}
            self.worker.submit(self._work, job, run_id)
            return self.records[job].copy()

    def _work(self, job: str, run_id: str) -> None:
        def progress(stage: str, state: str = "running") -> None:
            with self.lock:
                self.records[job].update(state=state, stage=stage)

        try:
            with self.heavy:
                progress("loading")
                self.store.process(run_id, "validated", progress)
            progress("complete", "succeeded")
        except Exception as exc:
            log.warning("audit failed (%s)", type(exc).__name__)
            progress(
                "Check row counts, class order and input integrity. Retry with a corrected run.",
                "failed",
            )

    def get(self, job: str) -> Doc:
        with self.lock:
            return self.records[job].copy()


def create_app(store: Store | None = None) -> FastAPI:
    registry = store or Store()
    jobs = Jobs(registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            jobs.worker.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(
        title="Blindspot", version="0.1.0", lifespan=lifespan, docs_url=None, redoc_url=None
    )

    @app.middleware("http")
    async def local_only(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        h = request.headers
        host = h.get("host", "").lower()
        if (
            not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host)
            or h.get("origin") not in (None, "http://" + host)
            or h.get("sec-fetch-site") not in (None, "same-origin", "none")
        ):
            return JSONResponse({"detail": "Use this app directly on localhost."}, status_code=403)
        if request.method not in ("GET", "HEAD"):
            if h.get("x-blindspot") != "1":
                return JSONResponse({"detail": "Missing local client header."}, status_code=403)
            if "transfer-encoding" in h or not h.get("content-length", "").isdecimal():
                return JSONResponse(
                    {"detail": "Provide a bounded request length."}, status_code=411
                )
            maximum = (
                registry.limits.upload_mib * 1024**2 + 65536
                if h.get("content-type", "").startswith("multipart/")
                else 65536
            )
            if len(h["content-length"]) > 12 or int(h["content-length"]) > maximum:
                return JSONResponse(
                    {"detail": "Input exceeds configured size limit."}, status_code=413
                )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def malformed(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Validation details can contain raw input fields or undecodable binary data.
        return JSONResponse(
            {"detail": "Invalid request. Check required fields, types and limits."},
            status_code=422,
        )

    @app.exception_handler(ValueError)
    async def invalid(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)[:240]}, status_code=400)

    @app.exception_handler(KeyError)
    async def missing(request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse({"detail": "Run, project or job not found."}, status_code=404)

    @app.get("/api/projects")
    def projects() -> list[Doc]:
        return registry.projects()

    @app.post("/api/projects", status_code=201)
    def project(payload: Project) -> Project:
        registry.create_project(payload.project, payload.name)
        return payload

    @app.post("/api/demo", status_code=201)
    def demo() -> Doc:
        with jobs.heavy:
            return {"runs": seed_demo(registry)}

    @app.post("/api/projects/{project}/runs/{run_id}", status_code=201)
    def upload(
        project: str,
        run_id: str,
        file: Annotated[UploadFile, File()],
        settings: Annotated[str, Form()] = "{}",
    ) -> Doc:
        if len(settings) > 16384:
            raise ValueError("model settings exceed the limit")
        try:
            options = Settings.parse(json.loads(settings))
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("supply a valid JSON settings object") from exc
        if file.size is not None and file.size > registry.limits.upload_mib * 1024**2:
            raise HTTPException(413, "File exceeds upload limit.")
        with TemporaryDirectory(dir=registry.root) as work:
            path = Path(work) / "predictions.npz"
            with path.open("wb") as dest:
                shutil.copyfileobj(file.file, dest, 1024**2)
            with jobs.heavy:
                return registry.register(project, run_id, path, options)

    @app.get("/api/runs")
    def runs() -> list[Doc]:
        return registry.list_runs()

    @app.get("/api/runs/{run_id}")
    def run(run_id: str) -> Doc:
        return registry.get(run_id)

    @app.post("/api/runs/{run_id}/audit", status_code=202)
    def audit(run_id: str) -> Doc:
        return jobs.submit(run_id)

    @app.get("/api/jobs/{job}")
    def progress(job: str) -> Doc:
        return jobs.get(job)

    @app.get("/api/runs/{run_id}/result")
    def result(run_id: str) -> Doc:
        return registry.snapshot(run_id)

    @app.get("/api/runs/{run_id}/slices")
    def slices(run_id: str) -> list[Doc]:
        return registry.snapshot(run_id)["slices"]

    @app.get("/api/runs/{run_id}/samples")
    def samples(
        run_id: str,
        group: int | None = None,
        errors_only: bool = False,
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
    ) -> Doc:
        rows = [
            r
            for r in registry.snapshot(run_id)["samples"]
            if (group is None or group == r["group"]) and (not errors_only or not r["correct"])
        ]
        return {"total": len(rows), "rows": rows[offset : offset + limit]}

    @app.post("/api/runs/{run_id}/recommendations")
    def recommend(run_id: str, payload: RequestQueue) -> Doc:
        with jobs.heavy:
            selected = registry.recommend(run_id, payload.budget, payload.strategy)
            return {"queue": selected, "queue_info": registry.snapshot(run_id)["queue_info"]}

    @app.get("/api/compare")
    def comparison(reference: str, current: str) -> Doc:
        return compare(registry.snapshot(reference), registry.snapshot(current))

    @app.get("/api/runs/{run_id}/queue.csv")
    def queue(run_id: str) -> Response:
        doc = registry.snapshot(run_id)
        if not doc["queue"]:
            raise ValueError("generate a queue first")
        return Response(
            queue_csv(doc["queue"]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{run_id}-queue.csv"'},
        )

    @app.get("/api/runs/{run_id}/report.{extension}")
    def download(run_id: str, extension: str) -> Response:
        if extension not in ("html", "json"):
            raise HTTPException(404, "Choose an HTML or JSON report.")
        doc = registry.snapshot(run_id)
        headers = {"Content-Disposition": f'attachment; filename="{run_id}-report.{extension}"'}
        if extension == "json":
            return JSONResponse(doc, headers=headers)
        return Response(render_html(doc), media_type="text/html", headers=headers)

    directory = Path(__file__).parent / "ui"
    if directory.is_dir():
        app.mount("/", StaticFiles(directory=directory, html=True), name="dashboard")
    return app
