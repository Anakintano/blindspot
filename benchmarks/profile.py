"""Paired, alternating-order timings on cached Waterbirds inputs. No synthetic timing data."""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from blindspot.active_learning import AcquisitionPool, acquire
from blindspot.core import SliceConfig
from blindspot.discovery import METHODS, Discoverer, fit_family
from blindspot.embeddings import unit_rows
from blindspot.statistics import validate
from blindspot.uncertainty import apply_temperature

from .common import environment, peak_mib, save_json
from .study import Study, audit_batch, fit_base


def _paired(a: Callable, b: Callable, check: Callable, repeats: int) -> dict[str, Any]:
    """Validate first. Time both orders, then measure traced allocation peaks separately."""
    check(a(), b())
    samples = [[], []]
    for i in range(repeats):
        for k in (0, 1) if i % 2 == 0 else (1, 0):
            t = perf_counter()
            result = (a, b)[k]()
            samples[k].append(perf_counter() - t)
            del result
    peaks = []
    for func in [a, b]:
        tracemalloc.start()
        result = func()
        peaks.append(tracemalloc.get_traced_memory()[1] / 1024**2)
        tracemalloc.stop()
        del result
    medians = np.median(samples, axis=1)
    return {
        "seconds": samples,
        "median_seconds": medians.tolist(),
        "traced_peak_mib": peaks,
        "median_ratio": float(medians[0] / medians[1]),
        "outputs_checked": True,
    }


def _old_unit(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("invalid matrix")
    scale = np.max(abs(a), axis=1, keepdims=True)
    scaled = a / np.where(scale > 0, scale, 1)
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    return scaled / np.where(norm > 0, norm, 1)


def compare_kernels(study: Study, repeats: int, cache_mib: int) -> dict[str, Any]:
    config = study.config
    seed = config["seeds"][0]
    budget = max(config["budgets"])
    base = fit_base(study, seed)
    roles = base.roles
    d = audit_batch(study, base, roles.discovery)
    v = audit_batch(study, base, roles.confirmation)
    cfg = SliceConfig(**config["slices"])

    def discover(shared: bool):
        models = (
            fit_family(d, cfg, seed=seed)
            if shared
            else {m: Discoverer(cfg, m, seed).fit(d) for m in METHODS}
        )
        return {k: model.membership(v.embeddings, v.probabilities) for k, model in models.items()}

    def exact(a, b):
        if a.keys() != b.keys():
            raise AssertionError("different policies")
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    model = Discoverer(cfg, seed=seed).fit(d)
    evidence = validate(
        model.membership(v.embeddings, v.probabilities).argmax(1), v.errors, cfg, seed=seed
    )
    x = study.features[roles.pool]
    anchors = study.features[roles.initial]
    p = apply_temperature(base.head.logits(x), base.temperature)
    m = model.membership(x, p)

    def query(shared: bool):
        pool = AcquisitionPool(x, p, anchors=anchors, cache_mib=cache_mib) if shared else None
        results = {}
        for name in config["methods"]:
            kwargs = dict(strategy=name, membership=m, evidence=evidence, seed=seed)
            choice = (
                pool.rank(budget, **kwargs)
                if pool
                else acquire(x, p, budget, anchors=anchors, **kwargs)
            )
            results[name + "_indices"] = choice.indices
            results[name + "_scores"] = choice.scores
        return results

    path = study.directory / "resnet.npy"

    def load(mapped: bool):
        a = np.load(path, allow_pickle=False, mmap_mode="r" if mapped else None)
        return a[roles.initial]

    return {
        "seed": seed,
        "pool_shape": list(x.shape),
        "budget": budget,
        "n_anchors": len(anchors),
        "distance_cache_mib": cache_mib,
        "kernels": {
            "normalization": _paired(
                lambda: _old_unit(study.features),
                lambda: unit_rows(study.features),
                np.testing.assert_array_equal,
                repeats,
            ),
            "load_initial": _paired(
                lambda: load(False), lambda: load(True), np.testing.assert_array_equal, repeats
            ),
            "fit_five": _paired(lambda: discover(False), lambda: discover(True), exact, repeats),
            "rank_eight": _paired(lambda: query(False), lambda: query(True), exact, repeats),
        },
        "peak_rss_mib": peak_mib(),
        "environment": environment(),
    }


def devices(root: Path, targets: list[str], repeats: int) -> dict[str, Any]:
    """Time warm forward passes and host copies on 96 already transformed images."""
    import torch
    from PIL import Image

    from .prepare_waterbirds import ARCHIVE_HASH, SOURCE, WILDS, fetch, resnet

    torch.set_num_threads(4)
    source = fetch(root / SOURCE, WILDS + SOURCE, ARCHIVE_HASH)
    model, transform = resnet(root, "cpu")
    images = []
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.lower().endswith((".jpg", ".png", ".jpeg")):
                continue
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("image not readable")
            with Image.open(io.BytesIO(stream.read())) as im:
                images.append(transform(im.convert("RGB")))
            if len(images) == 96:
                break
    if len(images) != 96:
        raise ValueError("incomplete inputs")
    x = torch.stack(images)
    ref = None
    rows = []
    with torch.inference_mode():
        for target in targets:
            model = model.to(target)
            for size in (1, 8, 32):

                def measure(model=model, target=target, size=size):
                    return torch.cat([model(a.to(target)).cpu() for a in x.split(size)]).numpy()

                warm = measure()
                if ref is None:
                    ref = warm
                if not np.isfinite(warm).all():
                    raise ValueError("nonfinite encoder output")
                times = []
                for _ in range(repeats):
                    t = perf_counter()
                    current = measure()
                    times.append(perf_counter() - t)
                    np.testing.assert_allclose(current, warm, atol=1e-5, rtol=1e-5)
                rows.append(
                    {
                        "device": target,
                        "batch_size": size,
                        "seconds": times,
                        "n": len(x),
                        "images_per_second": float(len(x) / np.median(times)),
                        "max_abs_delta_vs_first": float(abs(warm - ref).max()),
                        "min_cosine_vs_first": float(
                            (unit_rows(warm) * unit_rows(ref)).sum(1).min()
                        ),
                        "process_peak_mib": peak_mib(),
                    }
                )
    return {"results": rows, "torch_threads": 4, "environment": environment()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(".local/data"))
    p.add_argument("--config", type=Path, default=Path("experiments/waterbirds.json"))
    p.add_argument("--output", type=Path, default=Path("results/profile"))
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--cache-mib", type=int, default=32)
    p.add_argument("--devices", nargs="+", choices=["mps", "cpu", "cuda"])
    args = p.parse_args()
    if args.repeats < 1:
        p.error("positive repeats required")
    if args.devices:
        save_json(args.output / "devices.json", devices(args.data, args.devices, args.repeats))
    else:
        cfg = json.loads(args.config.read_text())
        save_json(
            args.output / "kernels.json",
            compare_kernels(Study(cfg, args.data), args.repeats, args.cache_mib),
        )
