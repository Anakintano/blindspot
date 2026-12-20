import json
import time

import pytest

from blindspot.artifacts import Limits, write_batches
from blindspot.demo import demo_batches
from blindspot.storage import Store

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from blindspot.api import create_app

HEADERS = {"X-Blindspot": "1"}


@pytest.fixture
def client(tmp_path):
    with TestClient(
        create_app(Store(tmp_path / "state")), base_url="http://127.0.0.1:8765", headers=HEADERS
    ) as c:
        yield c


def test_real_import_audit_job_queue_and_exports(client, tmp_path):
    assert client.get("/api/runs").json() == []
    assert (
        client.post("/api/projects", json={"project": "sensor", "name": "Research"}).status_code
        == 201
    )
    assert client.get("/api/projects").json() == [{"project": "sensor", "name": "Research"}]
    path = tmp_path / "test.npz"
    write_batches(path, demo_batches(34))
    with path.open("rb") as f:
        response = client.post(
            "/api/projects/sensor/runs/first",
            files={"file": ("../../test.npz", f)},
            data={"settings": json.dumps({"slices": {"k": 5}})},
        )
    assert response.status_code == 201, response.text
    assert response.json()["stage"] == "imported"
    assert client.get("/api/runs/first/result").status_code == 400
    job = client.post("/api/runs/first/audit").json()
    for _ in range(100):
        state = client.get("/api/jobs/" + job["id"]).json()
        if state["state"] in ("succeeded", "failed"):
            break
        time.sleep(0.02)
    assert state["state"] == "succeeded"
    assert client.get("/api/runs/first").json()["stage"] == "validated"
    assert len(client.get("/api/runs/first/slices").json()) == 5
    doc = client.get("/api/runs/first/result").json()
    assert doc["counts"]["confirmation"] == 800
    samples = client.get("/api/runs/first/samples?errors_only=true&limit=5").json()
    assert len(samples["rows"]) == 5 and all(not r["correct"] for r in samples["rows"])
    assert samples["total"] == doc["counts"]["errors"]
    assert client.get("/api/runs/first/samples?limit=-2").status_code == 422
    assert client.post("/api/runs/first/recommendations", json={"budget": 9999}).status_code == 422
    assert client.post("/api/runs/first/recommendations", json={"budget": 501}).status_code == 400
    reply = client.post(
        "/api/runs/first/recommendations", json={"budget": 12, "strategy": "failure"}
    )
    assert len(reply.json()["queue"]) == 12
    assert len(client.get("/api/runs/first/queue.csv").text.splitlines()) == 13
    report = client.get("/api/runs/first/report.html")
    assert report.headers["content-disposition"].startswith("attachment")
    assert "<svg" in report.text
    assert client.get("/api/runs/first/report.json").json()["seed"] == 17
    assert client.get("/api/compare?reference=first&current=first").json()["n"] == 800


def test_local_origin_and_bounded_request_errors(client):
    assert client.get("/api/runs", headers={"Host": "remote.example"}).status_code == 403
    assert client.get("/api/runs", headers={"Origin": "https://remote.example"}).status_code == 403
    assert client.get("/api/runs", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.post("/api/projects", headers={"X-Blindspot": ""}, json={}).status_code == 403
    assert client.post("/api/demo", headers={"Content-Length": str(10**9)}).status_code == 413
    assert client.get("/api/runs/unknown").status_code == 404
    assert client.get("/api/jobs/unknown").status_code == 404
    assert client.post("/api/projects", json={"project": "..", "name": "Example"}).status_code in (
        400,
        422,
    )
    assert (
        client.post("/api/projects/demo/runs/a", files={"file": ("bad.pt", b"invalid")}).status_code
        == 400
    )
    assert client.get("/api/runs").headers["x-content-type-options"] == "nosniff"


def test_job_failure_does_not_disclose_inputs(tmp_path, monkeypatch):
    store = Store(tmp_path / "data", Limits())
    from blindspot.cli import seed_demo

    seed_demo(store)

    def fail(*args, **kwargs):
        raise RuntimeError("private details")

    monkeypatch.setattr(store, "process", fail)
    with TestClient(create_app(store), base_url="http://localhost", headers=HEADERS) as client:
        r = client.post("/api/runs/sensor-original/audit")
        assert r.status_code == 202
        for _ in range(100):
            info = client.get("/api/jobs/" + r.json()["id"]).json()
            if info["state"] == "failed":
                break
            time.sleep(0.01)
        assert info["state"] == "failed"
        assert "private details" not in str(info)


def test_invalid_requests_do_not_echo_submitted_content(client):
    marker = "secret-sample-title"
    response = client.post("/api/projects", json={"project": "bad/" + marker, "name": "X"})
    assert response.status_code == 422 and marker not in response.text
    bad = client.post(
        "/api/runs/missing/recommendations",
        content=b"\xff\x00",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert bad.status_code == 422 and "detail" in bad.json()


def test_text_validation_precedes_sqlite_or_api_encoding(client):
    response = client.post(
        "/api/projects",
        content=rb'{"project":"demo","name":"\ud800"}',
        headers={"Content-Type": "application/json"},
    )
    assert 400 <= response.status_code < 500
    assert client.get("/api/projects").json() == []


def test_invalid_array_headers_do_not_echo_uploaded_bytes(client):
    import io
    import zipfile

    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("ids.npy", b"SECRET IDs are private")
    response = client.post("/api/projects/p/runs/a", files={"file": ("x.npz", raw.getvalue())})
    assert response.status_code == 400
    assert "SECRET" not in response.text
