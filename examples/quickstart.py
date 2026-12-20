"""Audit synthetic sensor predictions and export a local labeling queue. No downloads."""

import argparse
from pathlib import Path

from blindspot import Auditor, SliceConfig, compare
from blindspot.artifacts import read_batches, write_batches
from blindspot.demo import demo_batches
from blindspot.reporting import queue_csv


def audit(batches, name):
    return Auditor.from_partitions(
        batches["discovery"],
        batches["confirmation"],
        calibration=batches["calibration"],
        model_name=name,
        dataset_name="Sensor frames · synthetic demo",
        class_names=["Vertical", "Horizontal"],
        seed=17,
        config=SliceConfig(k=5),
    ).run()


def run(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "predictions.npz"
    write_batches(path, demo_batches())
    batches = read_batches(path)
    reference = audit(batches, "Axis detector")
    for evidence in reference.evidence:
        print(evidence.group, evidence.status, f"{evidence.errors}/{evidence.n} errors")

    queue = reference.recommend_samples(batches["pool"], budget=16, anchors=batches["anchors"])
    (output / "queue.csv").write_text(queue_csv(queue), encoding="utf-8")
    reference.export_report(output / "audit.json")
    reference.export_report(output / "audit.html")

    # Same rendered images and IDs, different measured pixels.
    alternate = audit(demo_batches(corrected=True), "Center crop")
    comparison = compare(reference.snapshot(), alternate.snapshot())
    for key in ("before", "after"):
        print(key, f"{comparison[key]['accuracy']:.3%} accuracy on the same confirmation rows")
    print(f"Open {output / 'audit.html'}")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".local/quickstart"))
    run(parser.parse_args().out)
