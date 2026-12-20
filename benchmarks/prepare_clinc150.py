"""Deduplicate the in-scope CLINC150 corpus and encode original utterances locally."""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import deduplicate, environment, fetch, peak_mib, save_arrays, save_json

URL = "https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/"
DIGESTS = {
    "data_full.json": "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    "domains.json": "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a",
}
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def encode(root: Path, output: Path, device: str, batch_size: int) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    torch.manual_seed(0)
    for filename, digest in DIGESTS.items():
        fetch(root / "clinc" / filename, URL + filename, digest)
    corpus = json.loads((root / "clinc" / "data_full.json").read_text())
    domains = json.loads((root / "clinc" / "domains.json").read_text())
    names = sorted(domains)
    coarse = {i: k for k, d in enumerate(names) for i in domains[d]}
    intents = sorted(coarse)
    group = {i: j for j, i in enumerate(intents)}
    if len(names) != 10 or len(group) != 150 or sum(map(len, domains.values())) != 150:
        raise ValueError("CLINC150 domain map incomplete or ambiguous")
    rows = [
        (text, intent, part)
        for part, key in enumerate(("train", "val", "test"))
        for text, intent in corpus[key]
    ]
    split = np.array([part for _, _, part in rows], dtype=np.int64)
    ids = deduplicate([canonical(text) for text, _, _ in rows], split)
    texts = [rows[i][0] for i in ids]
    y = np.array([coarse[rows[i][1]] for i in ids], dtype=np.int64)
    groups = np.array([group[rows[i][1]] for i in ids], dtype=np.int64)
    config = Path(__file__).parent / "configs"
    if not config.is_dir():
        config = config.parent.parent / "experiments"
    hashes = json.loads((config / "minilm-sha256.json").read_text())
    directory = root / "minilm"
    for name, digest in hashes.items():
        fetch(directory / name, f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", digest)
    model = SentenceTransformer(
        str(directory.resolve()),
        device=device,
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    vectors = np.empty((len(ids), 384), dtype=np.float32)
    start = perf_counter()
    max_mps = 0
    with torch.inference_mode():
        for a in range(0, len(ids), batch_size * 32):
            end = min(len(ids), a + batch_size * 32)
            vectors[a:end] = model.encode(
                texts[a:end],
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            if device == "mps":
                max_mps = max(max_mps, torch.mps.driver_allocated_memory())
            print(f"Encoded {end}/{len(ids)} utterances", flush=True)
    elapsed = perf_counter() - start
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("unexpected sentence norms")
    spec = save_arrays(
        root / "clinc150", ids=ids, y=y, groups=groups, split=split[ids], minilm=vectors
    )
    doc = {
        "dataset": "clinc150",
        "scope": "in-scope utterances, domain prediction",
        "files": DIGESTS,
        "weights": hashes,
        "model": MODEL,
        "revision": REVISION,
        "split_counts": np.bincount(split[ids]).tolist(),
        "original_split_counts": np.bincount(split).tolist(),
        "removed": len(rows) - len(ids),
        "intent_names": intents,
        "domain_names": names,
        "intent_domain": [coarse[i] for i in intents],
        "batch_size": batch_size,
        "device": device,
        "seconds_transform_inference": {"minilm": elapsed},
        "stream_seconds": elapsed,
        "peak_rss_mib": peak_mib(),
        "max_sampled_mps_driver_mib": max_mps / 1024**2,
        "environment": environment(),
        "arrays": spec,
    }
    save_json(root / "clinc150" / "manifest.json", doc)
    save_json(output / "preparation.json", doc)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".local/data"))
    cli.add_argument("--output", type=Path, default=Path("results/clinc150"))
    cli.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    cli.add_argument("--batch-size", type=int, default=32)
    args = cli.parse_args()
    encode(args.data, args.output, args.device, args.batch_size)
