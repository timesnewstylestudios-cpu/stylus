"""Hot-path functions. Cython when the extensions are built, otherwise Python.

The Cython modules are optional. Importing this module never fails because
they are missing. Build them with ``python setup.py build_ext --inplace``
after ``pip install -e ".[cython]"``.
"""

from __future__ import annotations

import numpy as np

try:
    from stylus import _cy_composite, _cy_features, _cy_replay

    BACKEND = "cython"
    _image_stats = _cy_features.image_stats
    _sample_indices = _cy_replay.sample_indices
    _blend_bar = _cy_composite.blend_bar
except ImportError:
    from stylus.pure import composite as _composite
    from stylus.pure import features as _features
    from stylus.pure import replay_sample as _replay

    BACKEND = "python"
    _image_stats = _features.image_stats
    _sample_indices = _replay.sample_indices
    _blend_bar = _composite.blend_bar


def image_stats(gray: np.ndarray) -> tuple[float, float, float]:
    array = np.ascontiguousarray(np.asarray(gray), dtype=np.uint8)
    if not array.flags.writeable:
        array = array.copy()
    mean, std, edge = _image_stats(array)
    return float(mean), float(std), float(edge)


def sample_indices(priorities: np.ndarray, n: int, seed: int) -> np.ndarray:
    weights = np.ascontiguousarray(priorities, dtype=np.float64)
    return np.asarray(_sample_indices(weights, int(n), int(seed) & 0xFFFFFFFF), dtype=np.int64)


def blend_bar(
    rgb: np.ndarray,
    y0: int,
    y1: int,
    red: int,
    green: int,
    blue: int,
    alpha: float,
) -> None:
    array = np.asarray(rgb)
    if not array.flags.c_contiguous:
        packed = np.ascontiguousarray(array)
        _blend_bar(packed, int(y0), int(y1), int(red), int(green), int(blue), float(alpha))
        array[...] = packed
        return
    _blend_bar(array, int(y0), int(y1), int(red), int(green), int(blue), float(alpha))
