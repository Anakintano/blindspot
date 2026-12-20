import json

import numpy as np
import pytest

from blindspot import Auditor, Batch, SliceConfig
from blindspot.adapters import CallbackAdapter, Dataset
from blindspot.demo import demo_batches
from blindspot.reporting import queue_csv
from blindspot.sdk import compare


def test_full_public_workflow_and_demo_findings(tmp_path):
    data = demo_batches(73)
    events = []
    a = Auditor.from_partitions(
        data["discovery"],
        data["confirmation"],
        calibration=data["calibration"],
        model_name="Tensor <test>",
        dataset_name="Shapes",
        class_names=["Vertical", "Horizontal"],
        config=SliceConfig(k=5),
        progress=events.append,
        seed=73,
    ).run()
    assert events[-1] == "complete"
    assert a.discover_slices() is a.discover_slices()
    assert a.validate_slices() == a.evidence
    assert any(r.confirmed for r in a.evidence)
    ranked = a.recommend_samples(data["pool"], budget=17, anchors=data["anchors"])
    assert len(set(item["id"] for item in ranked)) == 17
    assert all("label" not in row for row in ranked)
    out = a.export_report(tmp_path / "report.html")
    html = out.read_text()
    assert "Tensor &lt;test&gt;" in html and "Tensor <test>" not in html
    assert "confirmation" in html and "<svg" in html and "<script" not in html
    doc = a.snapshot()
    json.dumps(doc, allow_nan=False)
    assert len(doc["samples"]) == len(data["confirmation"])
    assert doc["calibration"]["temperature"] > 0
    assert len(doc["slices"]) == 5
    assert sum(r["n"] for r in doc["slices"]) == len(doc["samples"])
    assert doc["samples"][0]["metadata"]["image"].startswith("data:image/png;base64,")
    assert a.export_report(tmp_path / "report.json").is_file()
    with pytest.raises(ValueError):
        a.export_report(tmp_path / "report.txt")
    with pytest.raises(ValueError, match="unlabeled"):
        a.recommend_samples(data["discovery"], budget=1)
    with pytest.raises(ValueError, match="overlap"):
        a.recommend_samples(data["confirmation"].without_labels(), budget=1)


def test_array_and_callback_front_doors():
    data = demo_batches(3)
    b = data["discovery"]
    kwargs = dict(seed=5, config=SliceConfig(k=3), task="text_classification")
    arr = Auditor.from_arrays(
        ids=b.ids, embeddings=b.embeddings, labels=b.labeled(), logits=b.logits, **kwargs
    ).run()
    adapter = CallbackAdapter(
        lambda idx: {"embeddings": b.embeddings[idx], "logits": b.logits[idx]}
    )
    model = Auditor(
        model=adapter, dataset=Dataset(b.ids, np.arange(len(b)), labels=b.labels), **kwargs
    ).run()
    assert arr.evidence == model.evidence
    assert arr.temperature == model.temperature
    assert len(set(arr.discovery.ids) & set(arr.confirmation.ids)) == 0
    assert len(arr.recommend_samples(data["pool"], 0)) == 0
    assert arr.recommend_samples(data["pool"], 3, strategy="coreset") == arr.recommend_samples(
        data["pool"], 3, strategy="coreset"
    )


def test_confirmation_cannot_change_frozen_fit_or_temperature():
    data = demo_batches(42)
    d, c = data["discovery"], data["confirmation"]
    flipped = Batch(c.ids, c.embeddings, logits=c.logits, labels=1 - c.labeled())
    a, b = [
        Auditor.from_partitions(d, x, calibration=data["calibration"]).run() for x in (c, flipped)
    ]
    p = data["pool"]
    np.testing.assert_array_equal(a.membership(p), b.membership(p))
    assert a.temperature == b.temperature
    assert a.evidence != b.evidence
    with pytest.raises(ValueError, match="labels"):
        compare(a.snapshot(), b.snapshot())
    with pytest.raises(ValueError, match="overlap"):
        Auditor.from_partitions(d, d).run()


def test_comparison_uses_frozen_reference_groups_and_ids():
    data = demo_batches(9)
    d, c = data["discovery"], data["confirmation"]
    perfect = Batch(c.ids, c.embeddings, probabilities=np.eye(2)[c.labeled()], labels=c.labeled())
    a = Auditor.from_partitions(d, c).run()
    b = Auditor.from_partitions(d, perfect.take(np.arange(len(c))[::-1])).run()
    comparison = compare(a.snapshot(), b.snapshot())
    assert comparison["after"]["accuracy"] == 1
    assert sum(r["n"] for r in comparison["groups"]) == len(c)
    assert all(not r["regression"] for r in comparison["groups"])
    with pytest.raises(ValueError):
        compare(a.snapshot(), Auditor.from_partitions(d, c.take(np.arange(100))).run().snapshot())


def test_spreadsheet_queue_and_invalid_tasks():
    data = demo_batches(1)
    a = Auditor.from_partitions(data["discovery"], data["confirmation"]).run()
    q = a.recommend_samples(data["pool"], 3)
    q[0]["id"] = "=1+2"
    assert "'=1+2" in queue_csv(q)
    with pytest.raises(ValueError):
        Auditor.from_partitions(data["discovery"], data["confirmation"], task="regression").run()


def test_reconfiguring_auditor_cannot_change_an_existing_audit():
    data = demo_batches()
    owner = Auditor.from_partitions(
        data["discovery"], data["confirmation"], config=SliceConfig(k=5), seed=10
    )
    audit = owner.run()
    original = audit.snapshot()
    owner.config = SliceConfig(k=2)
    owner.model_name = "Another"
    owner.seed = 25
    assert audit.snapshot() == original
    assert owner.run().snapshot()["counts"]["candidates"] == 2


def test_snapshot_and_queue_edits_do_not_change_the_frozen_audit():
    data = demo_batches()
    audit = Auditor.from_partitions(data["discovery"], data["confirmation"]).run()
    q = audit.recommend_samples(data["pool"], 3)
    expected = q[0]["id"]
    doc = audit.snapshot()
    doc["class_names"].clear()
    doc["diagnostics"]["objective"].clear()
    doc["queue_info"]["strategy"] = "modified"
    q[0]["id"] = "unrelated"
    doc["queue"][0]["metadata"].clear()
    audit.validate_slices().pop()
    current = audit.snapshot()
    assert current["queue"][0]["id"] == expected
    assert current["queue"][0]["metadata"]
    assert current["queue_info"]["strategy"] == "failure"
    assert len(current["class_names"]) == 2
    assert current["diagnostics"]["objective"]
    assert len(current["slices"]) == 8


def test_adapter_cannot_substitute_ids_or_labels_when_selecting():
    parts = demo_batches()
    pool = parts["pool"]

    class Broken:
        def extract(self, data):
            return Batch(
                pool.ids, pool.embeddings, logits=pool.logits, labels=np.zeros(len(pool), dtype=int)
            )

    a = Auditor.from_partitions(parts["discovery"], parts["confirmation"], model=Broken()).run()
    with pytest.raises(ValueError, match="label"):
        a.recommend_samples(Dataset(pool.ids, pool.embeddings), 3)

    class Reordered:
        def extract(self, data):
            return pool.take(np.arange(len(pool))[::-1])

    b = Auditor.from_partitions(parts["discovery"], parts["confirmation"], model=Reordered()).run()
    with pytest.raises(ValueError, match="ID"):
        b.recommend_samples(Dataset(pool.ids, pool.embeddings), 3)


def test_worst_supported_accuracy_uses_reference_memberships_and_support():
    data = demo_batches(9)
    d, c = data["discovery"], data["confirmation"]
    ref = Auditor.from_partitions(d, c, config=SliceConfig(k=5)).run().snapshot()
    other = (
        Auditor.from_partitions(d, c, config=SliceConfig(k=7, min_support=len(c))).run().snapshot()
    )
    assert other["metrics"]["worst_supported_slice"] is None
    result = compare(ref, other)
    assert result["after"]["worst_supported_slice"] == pytest.approx(
        ref["metrics"]["worst_supported_slice"]
    )
    assert compare(other, ref)["after"]["worst_supported_slice"] is None


def test_staged_timing_counts_only_new_work(monkeypatch):
    from blindspot import sdk

    data = demo_batches()
    ticks = iter((0.0, 1.0, 5.0, 8.0, 20.0, 22.0))
    monkeypatch.setattr(sdk, "perf_counter", lambda: next(ticks))
    audit = Auditor.from_partitions(data["discovery"], data["confirmation"]).run(stage="prepared")
    assert audit.elapsed_seconds == 1
    audit.discover_slices()
    audit.discover_slices()
    assert audit.elapsed_seconds == 4
    audit.validate_slices()
    assert audit.snapshot()["resources"]["audit_seconds"] == 6
