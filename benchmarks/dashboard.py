"""Load matched Waterbirds audits from the prepared cache, without redistributing images."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from blindspot import Batch, SliceConfig
from blindspot.artifacts import write_batches
from blindspot.config import Settings
from blindspot.storage import Store
from blindspot.training import LinearHead, class_weights

from .common import file_digest
from .prepare_waterbirds import ARCHIVE_HASH, SOURCE, metadata
from .study import Study, fit_base


def _local_previews(root: Path, ids: list[int]) -> list[dict[str, str]]:
    """Embed downscaled confirmation inputs only in a local, private study."""
    from PIL import Image

    source = root / SOURCE
    if file_digest(source) != ARCHIVE_HASH:
        raise ValueError("wrong archive digest")
    with tarfile.open(source, "r:gz") as archive:
        table = archive.extractfile("./metadata.csv")
        if table is None:
            raise ValueError("Waterbirds metadata missing")
        rows = metadata(list(csv.DictReader(io.TextIOWrapper(table))))
    wanted = set(ids)
    paths = {r["img_filename"]: int(r["img_id"]) for r in rows if int(r["img_id"]) in wanted}
    previews = {}
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            filename = member.name.removeprefix("./")
            if filename not in paths:
                continue
            if not member.isfile() or member.size > 10_000_000:
                raise ValueError("invalid archive member")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("missing file")
            with Image.open(io.BytesIO(stream.read())) as im:
                small = im.convert("RGB")
            small.thumbnail((224, 224), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            small.save(buf, format="JPEG", quality=85)
            previews[paths[filename]] = {
                "image": "data:image/jpeg;base64,"
                + base64.b64encode(buf.getvalue()).decode("ascii"),
                "input": "Waterbirds v1.0 · local research preview",
            }
    if set(previews) != wanted:
        raise ValueError("incomplete Waterbirds preview set")
    return [previews[i] for i in ids]


def load_waterbirds(
    store: Store, config: Path, data: Path, seed: int, *, with_images: bool = False
) -> str:
    cfg = json.loads(config.read_text())
    study = Study(cfg, data)
    base = fit_base(study, seed)
    train = base.roles.initial
    previews = (
        _local_previews(data, study.ids[base.roles.confirmation].tolist()) if with_images else None
    )
    suffix = f"{seed}-local" if with_images else str(seed)
    balanced = LinearHead(study.classes, l2=cfg["l2"]).fit(
        study.features[train],
        study.labels[train],
        weights=class_weights(study.labels[train], study.classes),
    )
    store.create_project("Waterbirds", "Waterbirds", exist_ok=True)
    known = {r["run_id"] for r in store.list_runs()}
    for name, head, method in [
        ("balanced", balanced, "Class-balanced"),
        ("baseline", base.head, "ERM"),
    ]:
        run = f"{name}-{suffix}"
        if run in known:
            continue
        batches = {}
        for role in ("discovery", "confirmation", "calibration", "pool", "anchors"):
            idx = train if role == "anchors" else getattr(base.roles, role)
            x = study.features[idx]
            ids = [f"wb-{i:05d}" for i in study.ids[idx]]
            batches[role] = Batch(
                ids,
                x,
                logits=head.logits(x),
                labels=None if role in ("pool", "anchors") else study.labels[idx],
                metadata=previews if role == "confirmation" else None,
            )
        settings = Settings(
            model_name=f"ResNet-18 / {method}",
            dataset_name="Waterbirds v1.0",
            seed=seed,
            class_names=("Landbird", "Waterbird"),
            slices=SliceConfig(**cfg["slices"]),
        )
        with TemporaryDirectory() as work:
            path = Path(work) / "audit.npz"
            write_batches(path, batches)
            store.register("Waterbirds", run, path, settings)
            store.process(run)
    return f"baseline-{suffix}"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".local/data"))
    cli.add_argument("--home", type=Path, default=Path(".blindspot"))
    cli.add_argument("--config", type=Path, default=Path("experiments/waterbirds.json"))
    cli.add_argument("--seed", type=int, default=11)
    cli.add_argument(
        "--with-images",
        action="store_true",
        help="include licensed inputs in local confirmation previews and JSON only, keep private",
    )
    args = cli.parse_args()
    print(
        load_waterbirds(
            Store(args.home), args.config, args.data, args.seed, with_images=args.with_images
        )
    )
