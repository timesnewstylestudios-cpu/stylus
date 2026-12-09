"""Index sampling with a fixed LCG so the Cython port can match bit for bit.

Even steps are uniform. Odd steps walk the cumulative weight.
"""

from __future__ import annotations

import numpy as np


def sample_indices(priorities: np.ndarray, n: int, seed: int) -> np.ndarray:
    weights = np.asarray(priorities, dtype=np.float64)
    size = int(weights.shape[0])
    if size == 0 or n <= 0:
        return np.zeros(0, dtype=np.int64)
    total = float(weights.sum())
    if total <= 0.0:
        weights = np.ones(size, dtype=np.float64)
        total = float(size)
    cdf = np.cumsum(weights)
    state = (int(seed) & 0x7FFFFFFF) or 1
    out = np.empty(n, dtype=np.int64)
    for index in range(n):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        if index % 2 == 0:
            out[index] = state % size
        else:
            target = (state / 2147483647.0) * total
            position = 0
            while position < size - 1 and cdf[position] < target:
                position += 1
            out[index] = position
    return out
