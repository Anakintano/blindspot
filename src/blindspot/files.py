"""Private local outputs with atomic replacement in a trusted destination directory."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO


def check_file(path: Path) -> None:
    """Allow absent or regular files, rejecting even dangling symlinks."""
    if path.is_symlink():
        raise ValueError("symlinks are not allowed for stored files or outputs")
    if path.exists() and not path.is_file():
        raise ValueError("expected a regular file")


@contextmanager
def atomic_output(path: Path) -> Iterator[IO[bytes]]:
    """Close a private temporary file before publishing it under the requested name."""
    check_file(path)
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent)
    pending = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as output:
            yield output
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
