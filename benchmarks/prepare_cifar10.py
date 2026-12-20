"""Controlled CIFAR-10 subset with one seeded condition per source image."""

from __future__ import annotations

import argparse
import csv
import hashlib
import tarfile
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from blindspot.core import Int

from .common import deduplicate, environment, fetch, peak_mib, save_arrays, save_json
from .prepare_waterbirds import RESNET_HASH, resnet

URL = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
DIGEST = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
PAIRS = (
    "https://raw.githubusercontent.com/cvjena/cifair/4c2764277f5fda8fec6784a78c1818eab13236c5/meta/"
)
LISTS = {
    "duplicates_cifar10.csv": "4cb7e99a7dfff346082c9d8fa4c2989a196e4a37d1e58f75936046696f1ba6a4",
    "duplicates_cifar10_test.csv": "ef7b33e2f32d056cdb342046b437ee819541a07cb3bb0520a3ada9b9c035f532",
}
CONDITIONS = ("clean", "blur", "noise", "brightness", "contrast")


def assign_conditions(split: Int) -> Int:
    """Draw from train or evaluation mixtures without accessing classes."""
    rng = np.random.default_rng(4052)
    groups = np.empty(len(split), dtype=np.int64)
    train = split == 0
    groups[train] = rng.choice(5, size=int(train.sum()), p=[0.8, 0.05, 0.05, 0.05, 0.05])
    groups[~train] = rng.integers(0, 5, size=int((~train).sum()))
    return groups


def corrupt(pixels: np.ndarray, group: int, identifier: int) -> Any:
    from PIL import Image, ImageEnhance, ImageFilter

    image = Image.fromarray(pixels)
    if group == 0:
        return image
    if group == 1:
        return image.filter(ImageFilter.GaussianBlur(1.6))
    if group == 2:
        noise = np.random.default_rng(500000 + identifier).normal(0, 45, pixels.shape)
        return Image.fromarray(
            np.clip(np.rint(pixels.astype(float) + noise), 0, 255).astype(np.uint8)
        )
    if group == 3:
        return ImageEnhance.Brightness(image).enhance(1.65)
    if group == 4:
        return ImageEnhance.Contrast(image).enhance(0.25)
    raise ValueError("unknown condition")


def _batches(path: Path):
    keys = {f"cifar-10-batches-bin/data_batch_{i + 1}.bin": i for i in range(5)}
    keys["cifar-10-batches-bin/test_batch.bin"] = 5
    seen = set()
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name not in keys:
                continue
            if not member.isfile() or member.size != 3073 * 10_000 or member.name in seen:
                raise ValueError("invalid CIFAR binary data")
            seen.add(member.name)
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("cannot read CIFAR source")
            a = np.frombuffer(stream.read(), dtype=np.uint8).reshape(10_000, 3073)
            yield (
                keys[member.name] * 10_000,
                a[:, 0],
                a[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1),
            )
    if len(seen) != 6:
        raise ValueError("missing CIFAR batch")


def encode(root: Path, output: Path, device: str, batch_size: int) -> None:
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(0)
    archive = fetch(root / URL.split("/")[-1], URL, DIGEST)
    excluded = set()
    for name, digest in LISTS.items():
        with fetch(root / name, PAIRS + name, digest).open() as f:
            excluded.update(50000 + int(r["TestID"]) for r in csv.DictReader(f))
    content = [""] * 60000
    labels = np.zeros(60000, dtype=np.int64)
    for offset, y, px in _batches(archive):
        labels[offset : offset + len(y)] = y
        content[offset : offset + len(y)] = [hashlib.sha256(p.tobytes()).hexdigest() for p in px]
    eligible = np.array([i for i in range(60000) if i not in excluded])
    orig = (eligible >= 50000).astype(np.int64) * 2
    keep = eligible[deduplicate([content[i] for i in eligible], orig)]
    train = np.random.default_rng(4051).permutation(keep[keep < 50000])[:15000]
    ids = np.sort(np.concatenate((train, keep[keep >= 50000])))
    split = np.where(ids >= 50000, 2, np.isin(ids, train[12000:]).astype(int))
    groups = assign_conditions(split)
    model, transform = resnet(root, device)
    vectors = np.empty((len(ids), 512), dtype=np.float32)
    after = set()
    total = 0
    inference = 0.0
    max_mps = 0
    start = perf_counter()
    with torch.inference_mode():
        for offset, _, px in _batches(archive):
            rows = np.flatnonzero((ids >= offset) & (ids < offset + len(px)))
            for j in range(0, len(rows), batch_size):
                idx = rows[j : j + batch_size]
                altered = [corrupt(px[ids[i] - offset], int(groups[i]), int(ids[i])) for i in idx]
                after.update(hashlib.sha256(im.tobytes()).digest() for im in altered)
                t = perf_counter()
                vectors[idx] = (
                    model(torch.stack([transform(im) for im in altered]).to(device)).cpu().numpy()
                )
                inference += perf_counter() - t
                if device == "mps":
                    max_mps = max(max_mps, torch.mps.driver_allocated_memory())
                total += len(idx)
            print(f"Encoded {total}/{len(ids)} controlled examples", flush=True)
    if len(after) != len(ids) or total != len(ids):
        raise ValueError("post-corruption duplicate content or incomplete extraction")
    elapsed = perf_counter() - start
    spec = save_arrays(
        root / "cifar10", ids=ids, y=labels[ids], groups=groups, split=split, resnet=vectors
    )
    doc = {
        "dataset": "cifar10",
        "scope": "controlled subset",
        "archive_sha256": DIGEST,
        "weights": RESNET_HASH,
        "condition_names": CONDITIONS,
        "excluded_cifair_test": len(excluded),
        "exact_duplicates_removed_before_subsampling": len(eligible) - len(keep),
        "post_shift_unique": len(after),
        "split_counts": np.bincount(split).tolist(),
        "condition_counts": [np.bincount(groups[split == i]).tolist() for i in range(3)],
        "batch_size": batch_size,
        "device": device,
        "seconds_transform_inference": {"resnet": inference},
        "stream_seconds": elapsed,
        "peak_rss_mib": peak_mib(),
        "max_sampled_mps_driver_mib": max_mps / 1024**2,
        "environment": environment(),
        "arrays": spec,
    }
    save_json(root / "cifar10" / "manifest.json", doc)
    save_json(output / "preparation.json", doc)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".local/data"))
    cli.add_argument("--output", type=Path, default=Path("results/cifar10"))
    cli.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    cli.add_argument("--batch-size", type=int, default=32)
    args = cli.parse_args()
    encode(args.data, args.output, args.device, args.batch_size)
