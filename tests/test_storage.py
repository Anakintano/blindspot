import json
import zipfile

import numpy as np
import pytest

from blindspot.artifacts import Limits, read_batches, write_batches
from blindspot.config import Settings, read_config
from blindspot.demo import demo_batches
from blindspot.storage import Store


def test_numerical_archive_roundtrip_and_size_limits(tmp_path):
    data = demo_batches()
    bundle = tmp_path / "predictions.npz"
    write_batches(bundle, data)
    restored = read_batches(bundle)
    assert restored.keys() == data.keys()
    for key, b in restored.items():
        np.testing.assert_array_equal(b.logits, data[key].logits)
        assert b.metadata == data[key].metadata
    with pytest.raises(ValueError, match="limit"):
        read_batches(bundle, Limits(max_rows=100))
    with pytest.raises(ValueError):
        read_batches(bundle, Limits(upload_mib=1, unpacked_mib=1))


def test_npz_import_ignores_no_invalid_members_or_objects(tmp_path):
    p = tmp_path / "bundle.npz"
    for name, arr in [
        ("../labels", np.array([1])),
        ("labels", np.array([{}], dtype=object)),
        ("other", np.zeros(2)),
    ]:
        np.savez(p, **{name: arr})
        with pytest.raises(ValueError):
            read_batches(p)
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("labels.npy", b"not an array")
    with pytest.raises(ValueError):
        read_batches(p)
    with zipfile.ZipFile(p, "w") as z:
        import io

        buf = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            buf, {"shape": (999999999,), "fortran_order": False, "descr": "<f8"}
        )
        z.writestr("labels.npy", buf.getvalue())
    with pytest.raises(ValueError, match=r"size|limit"):
        read_batches(p)
    p.write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        read_batches(p)


def test_flat_import_honors_inferred_splits_and_optional_metadata(tmp_path):
    p = tmp_path / "flat.npz"
    n = 200
    np.savez(
        p,
        ids=np.array([str(i) for i in range(n)]),
        labels=np.arange(n) % 2,
        probabilities=np.full((n, 2), 0.5),
        embeddings=np.ones((n, 3)),
        metadata=np.array([json.dumps({"input": str(i)}) for i in range(n)]),
    )
    data = read_batches(p)
    assert data["dataset"].metadata[12] == {"input": "12"}
    store = Store(tmp_path / "local")
    store.create_project("study", "Study")
    store.register("study", "one", p, Settings())
    assert store.process("one", "prepared")["stage"] == "prepared"
    assert store.process("one", "discovered")["stage"] == "discovered"
    assert store.process("one", "validated")["stage"] == "validated"
    doc = store.snapshot("one")
    assert doc["counts"]["confirmation"] == 80
    assert store.list_runs()[0]["run_id"] == "one"
    with pytest.raises(ValueError):
        store.recommend("one", 5, "random")
    with pytest.raises(ValueError):
        store.register("study", "one", p, Settings())
    assert store.snapshot("one") == doc


def test_store_safety_and_lifecycle(tmp_path):
    path = tmp_path / "bundle.npz"
    write_batches(path, demo_batches(19))
    store = Store(tmp_path / "local")
    with pytest.raises(ValueError):
        store.create_project("../outside", "Example")
    store.create_project("demo", "Example")
    with pytest.raises(ValueError):
        store.register("demo", "../../other", path, Settings())
    store.register("demo", "one", path, Settings())
    with pytest.raises(ValueError):
        store.snapshot("one")
    with pytest.raises(KeyError):
        store.get("absent")
    store.process("one", "validated")
    q = store.recommend("one", 13, "failure")
    assert len(q) == 13 and store.snapshot("one")["queue"] == q
    assert store.get("one")["stage"] == "validated"
    store.process("one", "discovered")
    assert store.snapshot("one")["queue"] == q
    store.input_path("one").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="integrity"):
        store.process("one", "validated")


@pytest.mark.parametrize(
    "yaml",
    [
        "data: ../escape.npz",
        "data: /bad.npz",
        "data: x.npz\nextra: abc",
        "data: x.npz\nslices: {k: -1}",
        "data: x.npz\nslices: {k: 1024}",
        "data: x.npz\nseed: true",
        "data: !!python/name:os.getcwd ''",
        "data: &d x.npz\nname: *d",
        "data: x.npz\ndata: y.npz",
    ],
)
def test_config_validation(tmp_path, yaml):
    path = tmp_path / "config.yaml"
    path.write_text(yaml)
    with pytest.raises(ValueError):
        read_config(path)
