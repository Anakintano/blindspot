"""Boundaries between SDK objects, local files, the registry and serialized reports."""

import json
import os
import stat
from dataclasses import asdict

import numpy as np
import pytest

from blindspot import Auditor, Batch, SliceConfig
from blindspot.active_learning import Weights
from blindspot.artifacts import read_batches, write_batches
from blindspot.cli import main
from blindspot.config import Settings, read_config
from blindspot.demo import demo_batches
from blindspot.reporting import export_report
from blindspot.storage import Store
from blindspot.training import LinearHead


def test_queue_destinations_checked_before_a_saved_queue_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == main(["audit", "--config", "config.yaml"]) == 0
    assert main(["recommend", "--budget", "3"]) == 0
    store = Store()
    initial = store.snapshot("demo")
    source = tmp_path / "predictions.npz"
    before = source.read_bytes()
    link = tmp_path / "queue-link.csv"
    link.symlink_to(source)
    for destination in [source, link, store.db]:
        assert main(["recommend", "--budget", "6", "--output", str(destination)]) == 1
        assert source.read_bytes() == before
        assert store.snapshot("demo") == initial


def test_private_output_and_failed_write_preserves_previous_bytes(tmp_path, monkeypatch):
    path = tmp_path / "data.npz"
    data = demo_batches()
    write_batches(path, data)
    original = path.read_bytes()

    def interrupt(handle, **arrays):
        handle.write(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(np, "savez_compressed", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        write_batches(path, data)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_writers_reject_links_and_special_targets(tmp_path):
    target = tmp_path / "private"
    target.write_text("untouched")
    link = tmp_path / "report.json"
    link.symlink_to(target)
    head = LinearHead(2).fit([[-1], [1]], [0, 1])
    for write in [
        lambda: export_report({"schema": 1}, link),
        lambda: write_batches(link, demo_batches()),
        lambda: head.save(link),
    ]:
        with pytest.raises(ValueError):
            write()
        assert target.read_text() == "untouched" and link.is_symlink()
    with pytest.raises(ValueError, match="regular"):
        read_config(tmp_path)
    with pytest.raises(ValueError, match="regular"):
        write_batches(tmp_path, demo_batches())


def test_registry_rejects_links_and_missing_or_replaced_arrays(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    db = root / "registry.sqlite3"
    destination = tmp_path / "outside"
    db.symlink_to(destination)
    with pytest.raises(ValueError, match="symlink"):
        Store(root)
    assert not destination.exists()
    db.unlink()
    store = Store(root)
    source = tmp_path / "predictions.npz"
    write_batches(source, demo_batches())
    store.create_project("demo", "Local")
    store.register("demo", "one", source, Settings())
    store.input_path("one").unlink()
    with pytest.raises(ValueError, match="integrity"):
        store.inputs("one")
    store.input_path("one").mkdir()
    with pytest.raises(ValueError, match="integrity"):
        store.inputs("one")


def test_numpy_scalars_have_json_safe_native_equivalents():
    data = demo_batches()
    cfg = SliceConfig(k=np.int64(4), bootstrap=np.int32(50), tol=np.float32(1e-5))
    settings = Settings(seed=np.int64(7), slices=cfg)
    audit = Auditor.from_partitions(
        data["discovery"], data["confirmation"], **settings.auditor_options()
    ).run()
    audit.recommend_samples(data["pool"], np.int64(4), weights=Weights(coverage=np.float32(0.5)))
    assert json.loads(json.dumps(asdict(settings), allow_nan=False))["slices"]["k"] == 4
    report = json.loads(json.dumps(audit.snapshot(), allow_nan=False))
    assert report["queue_info"]["budget"] == 4
    assert report["queue_info"]["weights"]["coverage"] == 0.5


def test_strings_fail_before_irreversible_or_invalid_serialization(tmp_path):
    for invalid in ["id\x00", "\ud800"]:
        with pytest.raises(ValueError):
            Batch([invalid], [[1]], logits=[[1, 2]], labels=[0])
        with pytest.raises(ValueError):
            Settings(model_name=invalid)
        with pytest.raises(ValueError):
            Auditor(dataset=demo_batches()["discovery"], dataset_name=invalid)
    with pytest.raises(ValueError):
        Auditor(dataset=demo_batches()["discovery"], class_names="ab").run()
    path = tmp_path / "invalid.npz"
    np.savez(
        path,
        ids=["ok"],
        embeddings=[[1]],
        logits=[[1, 2]],
        labels=[0],
        metadata=np.frombuffer(b'[{"input":"\\ud800"}]', dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="UTF-8"):
        read_batches(path)


def test_overflowing_acquisition_coefficients_fail_before_scoring():
    with pytest.raises(ValueError, match="finite"):
        Weights(uncertainty=1e308, coverage=1e308)
