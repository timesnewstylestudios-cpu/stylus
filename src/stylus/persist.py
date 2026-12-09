"""Atomic file replacement.

A crash while bytes are still being written leaves the previous file in
place. The new file appears only after ``os.replace``, which is atomic on
the same filesystem. Partial ``*.tmp`` files are ignored by readers.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def fsync_file(path: Path) -> None:
    """Flush a finished file to disk.

    Windows rejects ``os.fsync`` on a read-only handle, so the file is opened
    for update even though nothing is written here.
    """

    with path.open("r+b") as handle:
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    """Write a numpy archive and replace ``path`` only when the archive is complete."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    if temporary.exists():
        temporary.unlink()
    np.savez(temporary, **arrays)
    fsync_file(temporary)
    os.replace(temporary, path)
