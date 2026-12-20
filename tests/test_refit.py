import numpy as np
import pytest

from blindspot import Auditor, Batch, SliceConfig
from blindspot.training import LinearHead


def example():
    rng = np.random.default_rng(1237)

    def data(role, n):
        x = rng.normal(size=(n, 5))
        y = (x[:, 0] + x[:, 1] > 0.2).astype(int)
        z = np.column_stack((-x[:, 0], x[:, 0]))
        return Batch([f"{role}-{i}" for i in range(n)], x, logits=z, labels=y)

    audit = Auditor.from_partitions(
        data("d", 400), data("v", 400), calibration=data("c", 80), config=SliceConfig(k=4)
    ).run()
    return audit, data("train", 70), data("pool", 130), data("test", 250), data("stop", 40)


@pytest.mark.parametrize("mode", ["erm", "class", "slice"])
def test_refit_only_reveals_queried_labels_and_holds_out_test(mode, tmp_path):
    a, train, pool, test, stop = example()
    queue = a.recommend_samples(pool.without_labels(), 25, anchors=train)
    lookup = dict(zip(pool.ids, pool.labeled(), strict=True))
    labels = {r["id"]: lookup[r["id"]] for r in reversed(queue)}
    a.queue.clear()  # public report records do not determine the allowed labels
    init = LinearHead(2).fit(train.embeddings, train.labeled())
    updated = a.refit_head(train, labels, weighting=mode, validation=stop, initial=init, patience=4)
    doc = updated.evaluate(test, groups=test.embeddings[:, 1] > 0.0)
    assert doc["n"] == 250 and doc["n_train"] == 95 and doc["n_queried"] == 25
    assert doc["after"]["accuracy"] > doc["before"]["accuracy"]
    assert sum(v["n"] for v in doc["slices"]["after"]["groups"].values()) == len(test)
    assert len(doc["groups"]["before"]["groups"]) == 2
    assert doc["corrected"] - doc["regressed"] == round(250 * doc["accuracy_delta"])
    assert doc["weighting"] == mode
    updated.head.save(tmp_path / "head.npz")
    restored = LinearHead.load(tmp_path / "head.npz")
    np.testing.assert_array_equal(
        restored.logits(test.embeddings), updated.head.logits(test.embeddings)
    )
    for batch in (a.discovery, a.calibration, a.confirmation, train, stop, pool):
        with pytest.raises(ValueError, match="overlap"):
            updated.evaluate(batch)


def test_refit_requires_sufficient_data_and_protects_roles():
    a, train, pool, test, _stop = example()
    with pytest.raises(ValueError, match="recommend"):
        a.refit_head(train, {"new": 0})
    queue = a.recommend_samples(pool.without_labels(), 3)
    labels = {r["id"]: 0 for r in queue}
    for wrong in (
        {},
        {**labels, "extra": 0},
        {**labels, queue[0]["id"]: 42},
        {**labels, queue[0]["id"]: False},
    ):
        with pytest.raises(ValueError):
            a.refit_head(train, wrong)
    for overlap in (a.calibration, a.discovery, a.confirmation, pool):
        with pytest.raises(ValueError, match="overlap"):
            a.refit_head(overlap)
        with pytest.raises(ValueError, match="overlap"):
            a.refit_head(train, labels, validation=overlap)
    with pytest.raises(ValueError, match="weighting"):
        a.refit_head(train, weighting="unknown")
    with pytest.raises(ValueError, match="ground-truth"):
        a.refit_head(train.without_labels())
    with pytest.raises(ValueError, match="ground-truth"):
        a.refit_head(train).evaluate(test.without_labels())
    simple = Auditor.from_partitions(a.discovery, a.confirmation).run()
    r = simple.refit_head(train)
    assert r.temperature == 1 and r.evaluate(test)["n_queried"] == 0
    assert "groups" not in r.evaluate(test)


def test_anchor_ids_cannot_reappear_as_queries_validation_or_test():
    a, train, pool, test, stop = example()
    anchors = train.take(np.arange(30))
    a.recommend_samples(pool.without_labels(), 10, anchors=anchors)
    fit = a.refit_head(train.take(np.arange(30, len(train))))
    fit.evaluate(test)
    with pytest.raises(ValueError, match="overlap"):
        fit.evaluate(anchors)
    with pytest.raises(ValueError, match="overlap"):
        a.refit_head(stop, validation=anchors)
    with pytest.raises(ValueError, match="overlap"):
        a.recommend_samples(anchors.without_labels(), 3)
    with pytest.raises(ValueError, match="overlap"):
        a.recommend_samples(test.without_labels(), 3, anchors=pool)
    # Initial training examples are allowed to coincide with training anchors.
    assert a.refit_head(train).n_train == len(train)


def test_one_audit_preserves_roles_across_multiple_refits_and_later_queues():
    audit, train, pool, test, stop = example()
    previous = audit.refit_head(train, validation=stop)
    previous.evaluate(test)
    # Alternative heads and strategies on identical partitions remain valid.
    alternate = audit.refit_head(train, weighting="class", validation=stop)
    assert alternate.evaluate(test)["n"] == len(test)
    with pytest.raises(ValueError, match="overlap"):
        audit.refit_head(test)
    with pytest.raises(ValueError, match="overlap"):
        audit.refit_head(train, validation=test)
    for seen in (test, train, stop):
        with pytest.raises(ValueError, match="overlap"):
            audit.recommend_samples(seen.without_labels(), 2)
    with pytest.raises(ValueError, match="overlap"):
        audit.recommend_samples(pool.without_labels(), 1, anchors=test)
    audit.recommend_samples(pool.without_labels(), 3, anchors=train)
    with pytest.raises(ValueError, match="overlap"):
        previous.evaluate(pool)
    assert previous.evaluate(test)["n"] == len(test)
