from hashlib import sha256

import numpy as np
import pytest

from benchmarks.common import deduplicate, fetch, file_digest, save_arrays
from benchmarks.prepare_waterbirds import metadata


def test_public_source_integrity(tmp_path):
    target = tmp_path / "source"
    target.write_bytes(b"abc")
    assert fetch(target, "https://invalid.invalid", sha256(b"abc").hexdigest()) == target
    with pytest.raises(ValueError, match="digest"):
        fetch(target, "https://invalid.invalid", "0" * 64)
    assert file_digest(target) == sha256(b"abc").hexdigest()


def test_metadata_source_identity_checks():
    rows = [
        dict(
            img_id=str(i),
            img_filename=f"{i}.jpg",
            place_filename=f"{i}bg",
            split="1",
            place="0",
            y="1",
        )
        for i in (2, 1)
    ]
    assert metadata(rows)[0]["img_id"] == "1"
    with pytest.raises(ValueError, match="place_filename"):
        metadata([rows[0], dict(rows[1], place_filename=rows[0]["place_filename"])])


def test_deduplication_keeps_test_precedence_and_saves_no_pickle(tmp_path):
    split = np.array([0, 0, 2, 1, 1, 0])
    selected = deduplicate(["a", "b", "b", "b", "a", "c"], split)
    assert selected.tolist() == [2, 4, 5]
    info = save_arrays(tmp_path, split=split[selected])
    assert info["split"]["shape"] == [3]
    assert np.load(tmp_path / "split.npy", allow_pickle=False).tolist() == [2, 1, 0]
    with pytest.raises(ValueError):
        save_arrays(tmp_path, wrong=np.array([object()]))
