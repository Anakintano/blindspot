"""Prepare per-image features for the Waterbirds research benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import tarfile
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .common import deduplicate, environment, fetch, peak_mib, save_arrays, save_json

WILDS = "https://huggingface.co/datasets/pangwei/wilds-waterbirds/resolve/9df26fc8b17c3e54650b0ee634ab2d7804c638f1/"
CLIP = "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/resolve/1a25a446712ba5ee05982a381eed697ef9b435cf/"
SOURCE = "waterbirds_v1.0.tar.gz"
ARCHIVE_HASH = "395444bbd7ca02036173877d72f9e818031e577d44b79e0fda7794c5e0072cc4"
RESNET = "resnet18-f37072fd.pth"
RESNET_HASH = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
CLIP_HASHES = {
    "config.json": "1284cbff35169abb23a1c5525a8b0f543c7bd191d4b9aed63880c1571bc4191c",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    "model.safetensors": "74813fbcdc750f235c9784c367ca1394d2a5c25eb0aac92761752ac239db7cff",
}


def metadata(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    for key in ["img_id", "img_filename", "place_filename"]:
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"reused {key} in Waterbirds")
    return sorted(rows, key=lambda r: int(r["img_id"]))


def resnet(root: Path, device: str) -> tuple[Any, Any]:
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    weights = fetch(root / RESNET, "https://download.pytorch.org/models/" + RESNET, RESNET_HASH)
    net = resnet18(weights=None)
    net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
    net.fc = torch.nn.Identity()
    return net.eval().to(device), ResNet18_Weights.IMAGENET1K_V1.transforms()


def clip_encoder(root: Path, device: str) -> tuple[Any, Any]:
    from torchvision import transforms as tr
    from transformers import CLIPVisionModelWithProjection

    for file, digest in CLIP_HASHES.items():
        fetch(root / "clip" / file, CLIP + file, digest)
    model, info = CLIPVisionModelWithProjection.from_pretrained(
        root / "clip",
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if info["missing_keys"] or info.get("mismatched_keys"):
        raise ValueError("CLIP checkpoint has missing or incompatible vision parameters")
    transform = tr.Compose(
        [
            tr.Resize(224, interpolation=tr.InterpolationMode.BICUBIC),
            tr.CenterCrop(224),
            tr.ToTensor(),
            tr.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
        ]
    )
    return model.eval().to(device), transform


def encode(root: Path, output: Path, device: str, batch_size: int, include_clip: bool) -> None:
    import torch
    from PIL import Image

    torch.manual_seed(0)
    torch.set_num_threads(4)
    source = fetch(root / SOURCE, WILDS + SOURCE, ARCHIVE_HASH)
    with tarfile.open(source, "r:gz") as archive:
        table = archive.extractfile("./metadata.csv")
        if table is None:
            raise ValueError("missing Waterbirds metadata")
        rows = metadata(list(csv.DictReader(io.TextIOWrapper(table))))
    n = len(rows)
    if n != 11788:
        raise ValueError("unexpected Waterbirds version")
    pos = {r["img_filename"]: i for i, r in enumerate(rows)}
    identifiers = np.array([int(r["img_id"]) for r in rows])
    split = np.array([int(r["split"]) for r in rows])
    y = np.array([int(r["y"]) for r in rows])
    place = np.array([int(r["place"]) for r in rows])
    models = {"resnet": resnet(root, device)}
    if include_clip:
        models["clip"] = clip_encoder(root, device)
    features = {k: np.zeros((n, 512), np.float32) for k in models}
    times = {k: 0.0 for k in models}
    digests = [""] * n
    images = []
    indices = []
    start = perf_counter()
    done = 0
    peak_device = 0
    with torch.inference_mode(), tarfile.open(source, "r|gz") as archive:
        for member in archive:
            key = member.name.removeprefix("./")
            if key not in pos:
                continue
            i = pos[key]
            if not member.isfile() or digests[i] or member.size > 10_000_000:
                raise ValueError("invalid or repeated image member")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("unreadable image")
            with Image.open(io.BytesIO(stream.read())) as opened:
                im = opened.convert("RGB")
            digests[i] = hashlib.sha256(im.tobytes()).hexdigest()
            images.append(im)
            indices.append(i)
            done += 1
            if len(indices) < batch_size and done < n:
                continue
            for name, (net, transform) in models.items():
                before = perf_counter()
                data = torch.stack([transform(image) for image in images]).to(device)
                pred = net(data)
                vector = pred if name == "resnet" else pred.image_embeds
                features[name][indices] = vector.cpu().numpy()
                times[name] += perf_counter() - before
            if device == "mps":
                peak_device = max(peak_device, torch.mps.driver_allocated_memory())
            if done % (batch_size * 25) == 0 or done == n:
                print(f"Encoded {done}/{n} images in {perf_counter() - start:.1f}s", flush=True)
            images.clear()
            indices.clear()
    if done != n or not all(digests):
        raise ValueError("incomplete image stream")
    elapsed = perf_counter() - start
    keep = deduplicate(digests, split)
    manifest = save_arrays(
        root / "waterbirds",
        ids=identifiers[keep],
        y=y[keep],
        groups=(2 * y + place)[keep],
        split=split[keep],
        **{k: v[keep] for k, v in features.items()},
    )
    data = {
        "dataset": "waterbirds",
        "archive_sha256": ARCHIVE_HASH,
        "content_hash": hashlib.sha256("".join(digests).encode()).hexdigest(),
        "duplicates_removed": n - len(keep),
        "split_counts": np.bincount(split[keep]).tolist(),
        "batch_size": batch_size,
        "device": device,
        "seconds_transform_inference": times,
        "stream_seconds": elapsed,
        "peak_rss_mib": peak_mib(),
        "max_sampled_mps_driver_mib": peak_device / 1024**2,
        "environment": environment(),
        "arrays": manifest,
        "weight_digests": {RESNET: RESNET_HASH, **(CLIP_HASHES if include_clip else {})},
    }
    save_json(root / "waterbirds" / "manifest.json", data)
    save_json(output / "preparation.json", data)
    print(f"Retained {len(keep)} unique images. Recorded {output / 'preparation.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".local/data"))
    parser.add_argument("--output", type=Path, default=Path("results/waterbirds"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument(
        "--batch-size", type=int, choices=range(1, 129), default=32, metavar="1..128"
    )
    parser.add_argument(
        "--skip-clip",
        action="store_true",
        help="Only for the main comparison, excludes representation ablation",
    )
    args = parser.parse_args()
    encode(args.data, args.output, args.device, args.batch_size, not args.skip_clip)
