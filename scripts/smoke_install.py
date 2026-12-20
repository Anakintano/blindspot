"""Test a non-editable installation from a fresh temporary working directory."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from http.client import HTTPConnection
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from blindspot.benchmarks import study

import blindspot
from blindspot import Auditor, SliceConfig
from blindspot.demo import demo_batches

BIN = Path(sys.executable).parent / ("blindspot.exe" if os.name == "nt" else "blindspot")


def checked(*args):
    result = subprocess.run(
        [BIN, *args, "--json"], check=True, text=True, capture_output=True, timeout=60
    )
    return json.loads(result.stdout)


def app_check():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen([BIN, "dashboard", "--port", str(port)])
    try:
        deadline = time.monotonic() + 20
        while process.poll() is None and time.monotonic() < deadline:
            try:
                conn = HTTPConnection("127.0.0.1", port, timeout=10)
                conn.connect()
                break
            except ConnectionRefusedError:
                time.sleep(0.05)
        else:
            raise RuntimeError("installed server did not start")

        def get(path):
            conn.request("GET", path)
            response = conn.getresponse()
            assert response.status == 200 and response.getheader("Cache-Control") == "no-store"
            return response.read()

        try:
            page = get("/").decode()
            asset = re.search(r'src="(/assets/[^"]+\.js)"', page)
            assert asset and len(get(asset[1])) > 1000
            assert json.loads(get("/openapi.json"))["info"]["version"] == version("blindspot-audit")
            assert len(json.loads(get("/api/runs/demo/result"))["samples"]) == 800
            assert len(json.loads(get("/api/runs/demo/slices"))) == 5
            assert len(get("/api/runs/demo/queue.csv").splitlines()) == 17
            assert b"Axis detector" in get("/api/runs/demo/report.html")
        finally:
            conn.close()
    finally:
        if process.poll() is None:
            if os.name == "nt":
                process.terminate()
            else:
                process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
                raise
    print("App · served the built JS, schema, observations, slices, queue and report")


def smoke(app):
    assert sys.flags.isolated and sys.flags.optimize == 0, "run with python -I and no -O"
    assert Path(blindspot.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    configs = Path(study.__file__).parent / "configs"
    assert all(
        (configs / f"{name}.json").is_file()
        for name in ["waterbirds", "cifar10", "clinc150", "minilm-sha256"]
    )
    data = demo_batches()
    audit = Auditor.from_partitions(
        data["discovery"],
        data["confirmation"],
        calibration=data["calibration"],
        config=SliceConfig(k=5),
        seed=17,
    ).run()
    assert sum(e.confirmed for e in audit.evidence) == 1
    np.testing.assert_allclose(audit.membership(data["pool"]).sum(1), 1)
    checked("init", "sensor")
    run = checked("audit", "--config", "sensor/config.yaml")
    assert run["stage"] == "validated" and run["summary"]["errors"] == 62
    selected = checked("recommend", "--run-id", "demo", "--budget", "16")
    with Path(selected["queue"]).open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 16
    checked("report", "--run-id", "demo", "--output", "report.json")
    assert len(json.loads(Path("report.json").read_text())["queue"]) == 16
    checked("demo")
    change = checked("compare", "--reference", "sensor-original", "--current", "sensor-cropped")
    assert change["n"] == 800 and change["after"]["accuracy"] > change["before"]["accuracy"]
    print(
        "Installed",
        version("blindspot-audit"),
        "· SDK, CLI, matched demo and configurations passed",
    )
    if app:
        app_check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--app", action="store_true", help="also check the installed server over loopback"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as base:
        previous = Path.cwd()
        try:
            os.chdir(base)
            os.environ["BLINDSPOT_HOME"] = str(Path(base) / "store")
            os.environ.pop("PYTHONPATH", None)
            smoke(args.app)
        finally:
            os.chdir(previous)
