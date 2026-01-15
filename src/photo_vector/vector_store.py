from __future__ import annotations

from pathlib import Path
import numpy as np


def append_vector(path: Path, vector: np.ndarray) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    vector = vector.astype(np.float32, copy=False)
    data = vector.tobytes(order="C")
    with path.open("ab") as handle:
        offset = handle.tell()
        handle.write(data)
    return offset, len(data)


def read_vector(path: Path, offset: int, n_bytes: int, dims: int) -> np.ndarray:
    with path.open("rb") as handle:
        handle.seek(offset)
        data = handle.read(n_bytes)
    vec = np.frombuffer(data, dtype=np.float32)
    if vec.size != dims:
        raise ValueError("Vector dims mismatch")
    return vec
