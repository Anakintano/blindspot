"""Bounded, non-executable numeric interchange for the CLI and local API."""

from __future__ import annotations

import io
import json
import math
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as npformat

from .core import Batch, check_disjoint, positive_int
from .files import atomic_output

ROLES = ("dataset", "calibration", "discovery", "confirmation", "pool", "anchors")
FIELDS = ("ids", "embeddings", "labels", "probabilities", "logits", "predictions", "metadata")
KEYS = {
    (("" if role == "dataset" else role + "_") + field + ".npy"): (role, field)
    for role in ROLES
    for field in FIELDS
}


@dataclass(frozen=True)
class Limits:
    upload_mib: int = 64
    unpacked_mib: int = 256
    max_rows: int = 50_000
    max_dimensions: int = 4096
    max_classes: int = 512

    def __post_init__(self) -> None:
        for key, value in vars(self).items():
            object.__setattr__(self, key, positive_int(value, key))


DEFAULT_LIMITS = Limits()


def _roles(data: dict[str, Batch]) -> None:
    if set(data) - set(ROLES):
        raise ValueError("unknown dataset role")
    explicit = set(data) & {"discovery", "confirmation", "calibration"}
    if "dataset" in data:
        if explicit:
            raise ValueError("do not mix automatic and explicit partitions")
    elif not {"discovery", "confirmation"} <= set(data):
        raise ValueError("supply a labeled dataset or both discovery and confirmation")
    for role, batch in data.items():
        if role in {"pool", "anchors"}:
            if batch.labels is not None:
                raise ValueError(f"{role} must be unlabeled")
        else:
            batch.labeled()
    check_disjoint(**data)


def write_batches(path: str | Path, batches: dict[str, Batch]) -> None:
    """Write validated arrays plus UTF-8 JSON metadata. No Python objects are stored."""
    _roles(batches)
    arrays: dict[str, Any] = {}
    for role, b in batches.items():
        prefix = "" if role == "dataset" else role + "_"
        arrays[prefix + "ids"] = np.asarray(b.ids)
        arrays[prefix + "embeddings"] = b.embeddings
        arrays[prefix + "logits"] = b.logits
        arrays[prefix + "probabilities"] = b.probabilities
        if b.labels is not None:
            arrays[prefix + "labels"] = b.labels
        if any(b.metadata):
            payload = json.dumps(
                b.metadata, allow_nan=False, separators=(",", ":"), ensure_ascii=False
            )
            arrays[prefix + "metadata"] = np.frombuffer(payload.encode("utf-8"), dtype=np.uint8)
    with atomic_output(Path(path)) as f:
        np.savez_compressed(f, **arrays)


def _array(
    archive: zipfile.ZipFile, entry: zipfile.ZipInfo, field: str, limits: Limits
) -> np.ndarray:
    with archive.open(entry) as f:
        try:
            version = npformat.read_magic(f)
            if version == (1, 0):
                shape, _, dtype = npformat.read_array_header_1_0(f, max_header_size=4096)
            elif version == (2, 0):
                shape, _, dtype = npformat.read_array_header_2_0(f, max_header_size=4096)
            else:
                raise ValueError("unsupported .npy version")
        except (ValueError, SyntaxError) as exc:
            # NumPy's diagnostics can include the literal header or file prefix.
            raise ValueError("invalid or unsupported .npy header") from exc
        if dtype.hasobject or dtype.kind not in "iufU" or dtype.itemsize < 1:
            raise ValueError("object, executable or unsupported array type")
        if (
            len(shape) not in (1, 2)
            or min(shape) < 1
            or math.prod(shape) * dtype.itemsize != entry.file_size - f.tell()
        ):
            raise ValueError("array size does not match its header")
        if field == "metadata":
            if len(shape) != 1 or (dtype.kind != "U" and dtype != np.uint8):
                raise ValueError("metadata must be a UTF-8 byte vector or per-row JSON strings")
            if (dtype.kind == "U" and shape[0] > limits.max_rows) or entry.file_size > 32 * 1024**2:
                raise ValueError("metadata size limit exceeded")
        else:
            if shape[0] > limits.max_rows:
                raise ValueError("row limit exceeded")
            if field == "ids":
                if dtype.kind != "U" or len(shape) != 1 or dtype.itemsize > 1024:
                    raise ValueError("IDs must be Unicode strings up to 256 characters")
            elif dtype.kind == "U" or dtype.itemsize > 8:
                raise ValueError("feature arrays require real numerical dtypes up to 64 bits")
            if field in ("embeddings", "logits", "probabilities"):
                limit = limits.max_dimensions if field == "embeddings" else limits.max_classes
                if len(shape) != 2 or shape[1] > limit:
                    raise ValueError(f"{field} exceeds width limit or has invalid dimensions")
            elif len(shape) != 1:
                raise ValueError("IDs, labels and predictions must be vectors")
    # Validate header, shape and declared bytes before NumPy allocates any array.
    stream = io.BytesIO(archive.read(entry))
    return np.load(stream, allow_pickle=False, max_header_size=4096)


def read_batches(path: str | Path, limits: Limits = DEFAULT_LIMITS) -> dict[str, Batch]:
    """Reject duplicate members, paths, pickles and oversized decompressed arrays."""
    src = Path(path)
    if not src.is_file() or src.stat().st_size > limits.upload_mib * 1024**2:
        raise ValueError("input missing or exceeds upload limit")
    blocks: dict[str, dict[str, Any]] = {}
    try:
        with zipfile.ZipFile(src, "r") as archive:
            entries = archive.infolist()
            if len(entries) > len(KEYS) or len({f.filename for f in entries}) != len(entries):
                raise ValueError("duplicate or excessive archive members")
            if sum(f.file_size for f in entries) > limits.unpacked_mib * 1024**2:
                raise ValueError("uncompressed input limit exceeded")
            numeric_bytes = 0
            for item in entries:
                if (
                    item.filename not in KEYS
                    or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or item.flag_bits & 1
                ):
                    raise ValueError("unrecognized or encrypted archive member")
                role, field = KEYS[item.filename]
                arr = _array(archive, item, field, limits)
                block = blocks.setdefault(role, {})
                if field == "ids":
                    block[field] = arr.tolist()
                elif field == "metadata":
                    rows = (
                        json.loads(arr.tobytes().decode("utf-8"))
                        if arr.dtype == np.uint8
                        else [json.loads(v) for v in arr]
                    )
                    if not isinstance(rows, list) or len(rows) > limits.max_rows:
                        raise ValueError("invalid metadata or row limit exceeded")
                    block[field] = rows
                else:
                    numeric_bytes += arr.size * 8
                    if numeric_bytes > limits.unpacked_mib * 1024**2:
                        raise ValueError("float64 conversion limit exceeded")
                    block[field] = arr
    except (
        zipfile.BadZipFile,
        EOFError,
        zlib.error,
        UnicodeError,
        RecursionError,
        TypeError,
        OverflowError,
        json.JSONDecodeError,
        NotImplementedError,
    ) as exc:
        raise ValueError("invalid NPZ archive or metadata") from exc
    if any(not {"embeddings", "ids"} <= set(values) for values in blocks.values()):
        raise ValueError("each partition requires IDs and embeddings")
    batches = {role: Batch(**values) for role, values in blocks.items()}
    _roles(batches)
    return batches
