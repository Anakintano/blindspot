"""Offline synthetic vision demonstration. All predictions come from pixel measurements."""

from __future__ import annotations

import base64
import struct
import zlib

import numpy as np

from .core import Batch, Metadata


def _png(pixels: np.ndarray) -> str:
    """Encode a small 8-bit grayscale demo input without a Pillow dependency."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    h, w = pixels.shape
    data = b"".join(b"\x00" + row.tobytes() for row in pixels)
    header = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    encoded = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(data))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def _render(
    n: int, rng: np.random.Generator, prefix: str, unlabeled: bool, corrected: bool
) -> Batch:
    y = rng.integers(0, 2, n)
    mode = rng.choice(3, n, p=[0.54, 0.28, 0.18])
    yy, xx = np.mgrid[-12:12, -12:12]
    offset = rng.uniform(-2.4, 2.4, n)[:, None, None]
    pos = np.where(y[:, None, None] == 0, xx, yy)
    stripe = np.exp(-0.5 * ((pos - offset) / 1.8) ** 2)
    brightness = np.array([0.11, 0.27, 0.44])[mode, None, None]
    contrast = np.array([0.71, 0.46, 0.29])[mode, None, None]
    # A fixed sensor artifact in backlight produces vertical edge glare.
    flare = (mode == 2)[:, None, None] * np.exp(-0.5 * ((xx - 7) / 1.65) ** 2)
    pixels = np.clip(
        brightness + contrast * stripe + 0.56 * flare + rng.normal(0, 0.135, stripe.shape), 0, 1
    )
    gray = np.rint(pixels * 255).astype(np.uint8)
    images = gray.astype(float) / 255
    measured = images[:, 6:18, 6:18] if corrected else images
    vertical = measured.mean(1).std(1)
    horizontal = measured.mean(2).std(1)
    score = (vertical - horizontal) * 34
    logits = np.column_stack((score, -score)) * 0.5
    # Observable features only. No labels, sensor mode or metadata enter the vector.
    cells = images.reshape(n, 4, 6, 4, 6).mean(axis=(2, 4)).reshape(n, -1)
    x = np.column_stack(
        (cells, images.mean((1, 2)), vertical, horizontal, images[:, :, 19:].mean((1, 2)))
    )
    meta: list[Metadata] = [
        {
            "lighting": ["Studio", "Diffuse", "Backlit"][m],
            "image": _png(img),
            "input": "24 × 24 grayscale sensor frame",
        }
        for img, m in zip(gray, mode, strict=True)
    ]
    return Batch(
        [f"{prefix}-{i + 1:04d}" for i in range(n)],
        x,
        logits=logits,
        labels=None if unlabeled else y,
        metadata=meta,
    )


def demo_batches(seed: int = 17, *, corrected: bool = False) -> dict[str, Batch]:
    """Independent roles from a seeded image generator, with an unlabeled pool."""
    rng = np.random.default_rng(seed)
    return {
        role: _render(n, rng, role, role in ("pool", "anchors"), corrected)
        for role, n in [
            ("calibration", 240),
            ("discovery", 640),
            ("confirmation", 800),
            ("anchors", 180),
            ("pool", 500),
        ]
    }
