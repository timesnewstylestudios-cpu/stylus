"""Pure Python hot paths, and the Cython ports when they have been built."""

import numpy as np

from stylus.native import BACKEND, blend_bar, image_stats, sample_indices
from stylus.pure.composite import blend_bar as py_blend
from stylus.pure.features import image_stats as py_stats
from stylus.pure.replay_sample import sample_indices as py_sample


def test_python_stats_sampling_and_blend() -> None:
    gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
    mean, std, edge = py_stats(gray)
    assert mean == float(gray.mean())
    assert std > 0
    assert edge > 0
    drawn = py_sample(np.array([1.0, 3.0, 2.0]), 8, 7)
    assert drawn.shape == (8,)
    assert int(drawn.min()) >= 0
    assert int(drawn.max()) <= 2
    rgb = np.zeros((6, 4, 3), dtype=np.uint8)
    py_blend(rgb, 1, 4, 10, 20, 30, 0.5)
    assert rgb[2, 0, 0] == 5
    assert rgb[2, 0, 1] == 10
    assert rgb[2, 0, 2] == 15
    assert rgb[0, 0, 0] == 0


def test_active_backend_matches_python() -> None:
    assert BACKEND in {"python", "cython"}
    gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
    assert np.allclose(image_stats(gray), py_stats(gray), atol=1e-6)
    priorities = np.array([1.0, 3.0, 2.0])
    assert np.array_equal(sample_indices(priorities, 8, 7), py_sample(priorities, 8, 7))
    left = np.zeros((6, 4, 3), dtype=np.uint8)
    right = np.zeros((6, 4, 3), dtype=np.uint8)
    blend_bar(left, 1, 4, 10, 20, 30, 0.5)
    py_blend(right, 1, 4, 10, 20, 30, 0.5)
    assert np.array_equal(left, right)


def test_cython_modules_match_when_built() -> None:
    try:
        from stylus import _cy_composite, _cy_features, _cy_replay
    except ImportError:
        assert BACKEND == "python"
        return
    assert BACKEND == "cython"
    gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
    assert np.allclose(_cy_features.image_stats(gray), py_stats(gray), atol=1e-5)
    priorities = np.array([1.0, 3.0, 0.0, 2.0], dtype=np.float64)
    assert np.array_equal(_cy_replay.sample_indices(priorities, 10, 99), py_sample(priorities, 10, 99))
    left = np.full((5, 3, 3), 8, dtype=np.uint8)
    right = left.copy()
    _cy_composite.blend_bar(left, 0, 2, 40, 0, 0, 0.25)
    py_blend(right, 0, 2, 40, 0, 0, 0.25)
    assert np.array_equal(left, right)
